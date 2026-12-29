"""Fit a bounded score correction from train_base, then freeze it for unseen categories."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .base_views import manifest, unpack
    from .context import TRAIN
    from .fusion import intersection
    from .quality import COLUMNS, ENDS, MODES, REFERENCE, features, load_table, vote
    from .scene import TRAIN_SHA
except ImportError:
    from base_views import manifest, unpack
    from context import TRAIN
    from fusion import intersection
    from quality import COLUMNS, ENDS, MODES, REFERENCE, features, load_table, vote
    from scene import TRAIN_SHA

RULES_SHA = '21e7ad95ac1c88a5a38c6f4f4243639053f1c5eb3ec280de05b1a6de1254dd66'
REGULARIZATION = 64.


def labels(det, truth):
    """Each Base target can support at most one box at each IoU threshold."""
    target = np.zeros((len(det), 10), dtype=float)
    if not len(det) or not len(truth):
        return target
    if np.any(np.diff(det[:, 1]) > 0):
        raise ValueError('match detections in descending score order')
    affinity = intersection(det[:, 2:], truth[:, 1:])
    affinity *= det[:, None, 0] == truth[None, :, 0]
    # Only touch predictions having at least one candidate, preserving score order.
    eligible = np.flatnonzero(affinity.max(1) >= .5)
    for col, threshold in enumerate(np.linspace(.5, .95, 10)):
        available = np.ones(len(truth), dtype=bool)
        for row in eligible:
            iou = affinity[row]*available
            k = iou.argmax()
            if iou[k] >= threshold:
                target[row, col] = 1.
                available[k] = False
    return target


def training_records():
    raw = TRAIN.read_bytes()
    rules = (TRAIN.parents[1]/'manifests/split_rules.json').read_bytes()
    if sha256(raw).hexdigest() != TRAIN_SHA or sha256(rules).hexdigest() != RULES_SHA:
        raise ValueError('changed training split')
    train, rules = json.loads(raw), json.loads(rules)
    mapping = (TRAIN.parents[2]/'v1/manifests/image_id_map.jsonl').read_bytes()
    if sha256(mapping).hexdigest() != rules['parent_checksums_sha256']['manifests/image_id_map.jsonl']:
        raise ValueError('unexpected scene manifest')
    groups = {}
    for row in map(json.loads, mapping.splitlines()):
        if row['exported'] and row['split'] == 'train':
            key = (row['source'], row['group_id'])
            code = sha256(json.dumps(key).encode()).digest()
            groups[row['image_id']] = int.from_bytes(code[:8], 'big') % 5 == 0
    if set(groups) != {i['id'] for i in train['images']}:
        raise ValueError('training partition mismatch')
    novel = {k for cohort in rules['cohorts'].values() for k in cohort}
    by_image = defaultdict(list)
    for a in train['annotations']:
        if a['category_id'] in novel or a.get('iscrowd') or a.get('ignore'):
            raise ValueError('expected clean Base targets')
        x, y, w, h = a['bbox']
        by_image[a['image_id']].append([a['category_id'], x, y, x+w, y+h])
    return groups, sorted(novel), by_image


def samples(base):
    folder = base/'base_views'
    meta = json.loads((folder/'done.json').read_bytes())
    cache = folder/'base_views.npz'
    digest = sha256(cache.read_bytes()).hexdigest()
    if (meta['views_sha256'] != digest or meta['input_sha256'] != REFERENCE or
            meta['train_sha256'] != TRAIN_SHA or meta['job']['profile'] != 'base_views'):
        raise ValueError('unrecognized student, training split or raw detections')
    with np.load(cache, allow_pickle=False) as z:
        packed = dict(z)
    groups, novel, gt = training_records()
    x, y, labels_by_box, held = [], [], [], []
    images = manifest()
    for im, views, raw in unpack(images, packed):
        key, w, h = im['id'], im['width'], im['height']
        if key not in gt or len(views) == 1:
            continue
        det = vote(raw, views, w, h)
        # Restrict supervision to Base. Compute the features before filtering
        # so mutual matching and competition use exactly the deployment inputs.
        all_x = features(det, raw, views, w, h)
        mask = ~np.isin(det[:, 0], novel)
        t = labels(det[mask], np.asarray(gt[key]))
        eligible = all_x[mask, COLUMNS.index('log_short')] < np.log2(56./16.)
        if not eligible.any():
            continue
        x.append(all_x[mask][eligible])
        y.append(np.column_stack((t[eligible].mean(1), t[eligible, 0])))
        labels_by_box.append(det[mask, 0][eligible].astype(int))
        held.append(np.full(int(eligible.sum()), groups[key]))
    result = tuple(np.concatenate(v) for v in (x, y, labels_by_box, held))
    if set(result[2]).intersection(novel) or len(result[0]) < 1000:
        raise ValueError('insufficient or contaminated calibration targets')
    return result, dict(views_sha256=digest, images=len(images), fit_images=len(x),
                        held_images=int(sum(a[0] for a in held)), excluded_ids=novel)

def weight_by_class(classes):
    _, index, counts = np.unique(classes, return_inverse=True, return_counts=True)
    raw = np.sqrt(len(classes)/len(counts)/counts[index]).clip(.25, 4.)
    return raw/raw.mean()


def log_loss(z, target):
    return np.logaddexp(0., z)-target*z


def fit(x, target, weight, stop):
    """Ridge logistic regression with fractional labels and a free intercept."""
    if (x.shape != (len(target), len(COLUMNS)) or not len(x) or np.ptp(target) == 0 or
            not np.isfinite(x).all() or not np.all((target >= 0) & (target <= 1)) or
            not np.isfinite(weight).all() or np.any(weight <= 0) or
            weight.shape != target.shape or stop not in ENDS.values() or not np.all(x[:, 0] == 1.)):
        raise ValueError('invalid quality examples')
    a = x[:, :stop].copy()
    mean, scale = a.mean(0), a.std(0).clip(.05, None)
    mean[0], scale[0] = 0., 1.
    a = (a-mean)/scale
    penalty = np.eye(stop)*REGULARIZATION
    penalty[0, 0] = 0.
    b = np.zeros(stop)
    def objective(v):
        return weight @ log_loss(a @ v, target)+.5*(v @ penalty @ v)
    for _ in range(50):
        p = 1./(1.+np.exp(-(a @ b).clip(-60., 60.)))
        grad = a.T @ (weight*(p-target))+penalty @ b
        if np.abs(grad).max() < 1e-7*weight.sum():
            break
        hessian = (a.T*(weight*p*(1.-p))) @ a+penalty
        direction = np.linalg.solve(hessian, grad)
        scale_step = 1.
        prev = objective(b)
        while objective(b-scale_step*direction) > prev-1e-4*scale_step*(grad @ direction):
            scale_step *= .5
            if scale_step < 2.**-30:
                raise ValueError('quality objective did not decrease')
        b -= scale_step*direction
    else:
        raise ValueError('calibration did not converge')
    coef = np.zeros(len(COLUMNS))
    coef[:stop] = b/scale
    coef[0] -= mean @ coef[:stop]
    return coef


def learn(x, y, classes):
    w = weight_by_class(classes)
    model = {}
    for mode in ('score', 'size', 'repeat', 'sphere', 'score50', 'loose'):
        which = int(mode in ('score50', 'loose'))
        depth = {'score50':'score', 'loose':'repeat'}.get(mode, mode)
        model[mode] = fit(x, y[:, which], w, ENDS[depth])
    return model


def train(base):
    (x, y, classes, held), info = samples(base)
    heldout = learn(x[~held], y[~held], classes[~held])
    loss = {}
    for k, beta in heldout.items():
        index = int(k in ('score50', 'loose'))
        loss[k] = float(log_loss(x[held] @ beta, y[held, index]).mean())
    full = learn(x, y, classes)
    residual = {k: (full[k]-full['score50' if k == 'loose' else 'score']).round(10).tolist() for k in MODES}
    files = ('fit_quality.py', 'quality.py', 'base_views.py', 'consensus.py', 'fusion.py',
             'geometry.py', 'size_policy.py', 'stability.py', 'scene.py')
    code = {f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in files}
    record = dict(info, train_sha256=TRAIN_SHA, reference_sha256=REFERENCE, rules_sha256=RULES_SHA,
                  code=code, columns=COLUMNS, examples=len(x), held=int(held.sum()),
                  classes=sorted(map(int, set(classes))), held_loss=loss,
                  mean_targets=y.mean(0).tolist(), regularization=REGULARIZATION,
                  coefficients={k:v.tolist() for k,v in full.items()}, delta=residual)
    dest = base/'quality.json'
    if not dest.exists():
        with dest.open('x', encoding='utf8', newline='\n') as f:
            f.write(json.dumps(record, separators=(',', ':'), allow_nan=False)+'\n')
    stored, digest = load_table(dest)
    original = json.loads(dest.read_bytes())
    for k, v in record.items():
        if k not in ('held_loss', 'coefficients', 'mean_targets', 'delta', 'columns') and v != original[k]:
            raise ValueError('training record changed: '+k)
    for k, v in residual.items():
        np.testing.assert_allclose(stored[k], v, rtol=0., atol=1e-8)
    for k, v in loss.items():
        np.testing.assert_allclose(original['held_loss'][k], v, rtol=0., atol=1e-8)
    for k, v in full.items():
        np.testing.assert_allclose(original['coefficients'][k], v, rtol=0., atol=1e-8)
    np.testing.assert_allclose(original['mean_targets'], record['mean_targets'], rtol=0., atol=1e-8)
    print(dest.name, digest, len(x), 'examples', info['fit_images'], 'train images',
          int(held.sum()), 'held detections', {k:round(v,6) for k,v in loss.items()})
    return stored


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base', type=Path)
    train(cli.parse_args().base)
