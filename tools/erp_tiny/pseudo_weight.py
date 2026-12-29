"""Estimate which small pseudo labels to trust using only their training-view evidence."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .scene import TRAIN_SHA
except ImportError:
    from scene import TRAIN_SHA


FIELDS = ('bias', 'logit', 'score',
          'log_side', 'log_aspect', 'elongation', 'resolution', 'cut',
          'votes', 'global', 'halves', 'bands', 'zoom4', 'zoom6', 'span', 'dual_zoom',
          'abs_lat', 'strict_erp')
DEPTHS = dict(score=3, size=8, views=16, sphere=18)
TAGS = {'erp': 1, 'left': 2, 'right': 2, **{'band'+str(i): 3 for i in range(4)}, 'z4': 4, 'z6': 6}
TARGETS = ('match50', 'mean_iou_match')
MODES = {'size', 'views', 'sphere', 'shuffled', 'views50'}
TABLES = {
    'teacher': 'cf500b876b7de7eca88fa618aa71c163fd06450108eeb35fe3b0f8037fe5edc2',
    'micro': 'db2af8aeca6181be2b654aa4a15d13403dd0bb35bc54ff3da1c06d335884010b',
}


def frozen(source):
    path = Path(__file__).resolve().parents[2]/'configs/baron/ov_erp/tiny'/('weight_'+source+'.json')
    digest = TABLES[source]
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('changed training-only coefficients')
    return path, digest


def logit(s):
    s = np.clip(s, 1e-5, 1-1e-5)
    return np.log(s)-np.log1p(-s)


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z, -60, 60)))


def examples(data):
    """Rows stay in the raw bank order. Image size refers to the original ERP."""
    images = {x['id']: x for x in data['images']}
    idx, image, cat, sizes, values = [], [], [], [], []
    for i, row in enumerate(data['annotations']):
        views = set(row['views'])
        s = float(row['score'])
        if not views or not views <= TAGS.keys() or not 0 <= s <= 1:
            raise ValueError('unexpected teacher observation')
        if s < (.18 if len(views) >= 2 else .35):
            continue
        im = images[row['image_id']]
        w, h = im['width'], im['height']
        left, top, bw, bh = row['bbox']
        if (min(bw, bh) <= 0 or min(left, top) < -.001 or
                left+bw > w+.001 or top+bh > h+.001):
            raise ValueError('incorrect teacher sizes')
        side = min(bw, bh)*min(1333./w, 800./h)
        if side >= 32:
            continue
        scales = {TAGS[x] for x in views}
        ratio = np.log2(bw/bh)
        idx.append(i)
        image.append(im['id'])
        cat.append(row['category_id'])
        sizes.append(side)
        edge = min(left, w-left-bw, top, h-top-bh) <= 1.
        values.append([1., 0., s, np.log2(side/16), ratio, abs(ratio),
                       np.log2(w/2048), edge, len(views), 1 in scales, 2 in scales,
                       3 in scales, 4 in scales, 6 in scales, np.log2(max(scales)/min(scales)),
                       {4, 6} <= scales, abs((top+bh*.5)/h-.5)*2., w == 2*h])
    x = np.asarray(values, float).reshape(-1, len(FIELDS))
    x[:, 1] = logit(x[:, 2])
    if not np.isfinite(x).all():
        raise ValueError('nonfinite training observation')
    return (np.asarray(idx, int), np.asarray(image, int), np.asarray(cat, int),
            np.asarray(sizes, float), x)


def strata(cat, sizes):
    if (cat.shape != sizes.shape or len(cat.shape) != 1 or np.any(cat < 1)
            or not np.all((sizes > 0) & (sizes < 32))):
        raise ValueError('invalid size strata')
    codes = cat*3+np.searchsorted([8., 16.], sizes, side='right')
    for c in np.unique(codes):
        yield np.flatnonzero(codes == c)


def adjust(scores, residual, cat, sizes, shuffle=False):
    """Keep regression weight mass per class and size band. A placebo scrambles the residual."""
    if not (scores.shape == residual.shape == cat.shape == sizes.shape
            and np.isfinite(residual).all() and np.all((scores > 0) & (scores <= 1))):
        raise ValueError('invalid supervision')
    new = scores.astype(float).copy()
    random = np.random.default_rng(3407)
    for inds in strata(cat, sizes):
        if len(inds) <= 1:
            continue
        s = scores[inds]
        r = residual[inds]
        if shuffle:
            r = random.permutation(r)
        # The coefficients describe a change of log-odds relative to score alone.
        # Adapt gently, within a factor of two, without changing which boxes are positive.
        z = logit(s)+.5*np.clip(r, -6., 6.)
        def apply(b):
            return np.clip(sigmoid(z+b), .5*s, np.minimum(1., 2.*s))
        lo, hi = -30., 30.
        for _ in range(52):
            mid = (lo+hi)/2
            if apply(mid).sum() < s.sum():
                lo = mid
            else:
                hi = mid
        new[inds] = apply((lo+hi)/2)
        if not np.isclose(new[inds].sum(), s.sum(), rtol=0., atol=1e-7):
            raise ValueError('class/size regression weight changed')
    return new


def estimate(x, coef, mode):
    if mode not in MODES:
        raise ValueError('unknown reweighting mode')
    target = TARGETS[0] if mode == 'views50' else TARGETS[1]
    key = 'views' if mode in ('views50', 'shuffled') else mode
    a, b = (np.asarray(coef[target][m], dtype=float) for m in (key, 'score'))
    if (a.shape != (len(FIELDS),) or b.shape != a.shape or not np.isfinite([a, b]).all()
            or np.any(a[DEPTHS[key]:]) or np.any(b[DEPTHS['score']:])):
        raise ValueError('invalid pseudo-label coefficients')
    return x @ (a-b)


def assign(data, table, mode, novel):
    pos, _, cat, sizes, x = examples(data)
    keep = np.isin(cat, novel)
    idx = pos[keep]
    if len(idx) == 0:
        raise ValueError('no eligible training labels')
    old = x[keep, 2]
    new = adjust(old, estimate(x[keep], table['coef'], mode), cat[keep], sizes[keep], mode == 'shuffled')
    output = np.array([b['score'] for b in data['annotations']], dtype=float)
    output[idx] = new
    return output, dict(mode=mode, candidates=int(len(idx)), changed=int(np.sum(abs(new-old) > 1e-5)),
                        old_mass=float(old.sum()), new_mass=float(new.sum()),
                        old_cls_mass=float(np.sqrt(old).sum()), new_cls_mass=float(np.sqrt(new).sum()),
                        decreased=int((new < old-1e-5).sum()), increased=int((new > old+1e-5).sum()))


def weights(teacher, calibration, mode, novel, expected_sha):
    """Bind a frozen model to one exact training-only teacher export."""
    raw = Path(teacher).read_bytes()
    data = json.loads(raw)
    payload = Path(calibration).read_bytes()
    table = json.loads(payload)
    if (sha256(payload).hexdigest() != expected_sha or table.get('fields') != list(FIELDS)
            or table.get('teacher_sha256') != sha256(raw).hexdigest()
            or table.get('train_sha256') != TRAIN_SHA or table.get('novel') != sorted(novel)
            or data['info']['train_sha256'] != TRAIN_SHA or data['info']['role'] != 'training_only'):
        raise ValueError('wrong training weights or teacher')
    new, stats = assign(data, table, mode, novel)
    by_image = {im['id']: [] for im in data['images']}
    # Scores stay separate from the bank. Selection, crops, NMS and RPN use its original values.
    for rec, s in zip(data['annotations'], new):
        by_image[rec['image_id']].append([rec['score'], s])
    return {k: np.asarray(v, np.float32).reshape(-1, 2) for k,v in by_image.items()}, stats
