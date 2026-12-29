"""Score only: learn how repeated scale observations affect localization on Base boxes."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .consensus import pairs, refine
    from .fusion import merge, intersection
    from .scene import TRAIN_SHA
    from .stability import short_side
except ImportError:
    from consensus import pairs, refine
    from fusion import merge, intersection
    from scene import TRAIN_SHA
    from stability import short_side


# Coefficients shared by every category. Class IDs are used for local matching only.
COLUMNS = ('bias', 'logit', 'score',
           'log_short', 'elongation', 'view_scale', 'log_source', 'visible',
           'repeats', 'best_iou', 'second_iou', 'best_score', 'second_score', 'rival',
           'erp', 'latitude', 'angular_loss', 'latitude_repeat')
ENDS = dict(score=3, size=8, repeat=14, sphere=18)
MODES = ('size', 'repeat', 'sphere', 'loose')
REFERENCE = '3be3c623ad6692d505a6e4b02a34d29881be6613063132a3a0ca507853b59b44'


def vote(raw, views, w, h):
    if len(views) == 1 and views[0] == 'native' and len(raw) == 1:
        return raw[0].copy()
    if len(raw) != 3 or len(views) != 3 or views[0] != 'native':
        raise ValueError('expected global plus two adjacent detail scales')
    detail = refine(*raw[1:], w, h, views[1:], 'vote')
    return merge(raw[0], np.concatenate(detail), w, h, 'support')


def features(det, raw, views, w, h):
    if len(raw) != 3 or len(views) != 3 or len(set(views)) != 3 or views[0] != 'native':
        raise ValueError('expected three different scales')
    if not len(det):
        return np.empty((0, len(COLUMNS)))
    n = len(det)
    iou, support, size = (np.zeros((n, 3)) for _ in range(3))
    source = np.full_like(iou, -1.)
    rival = np.zeros(n)
    for k, (view, rows) in enumerate(zip(views, raw)):
        size[:, k] = short_side(det[:, 2:], w, h, view)
        if not len(rows):
            continue
        overlap = intersection(det[:, 2:], rows[:, 2:])
        other = (overlap >= .5) & (det[:, None, 0] != rows[None, :, 0])
        rival = np.maximum(rival, (other*rows[None, :, 1]).max(1))
        i, j = pairs(det, rows)
        if not len(i):
            continue
        scores = rows[j, 1]
        same = (det[i, 2:] == rows[j, 2:]).all(1)
        source[i[same], k] = scores[same]
        iou[i, k] = overlap[i, j]
        support[i, k] = scores
    if np.any(source.max(1) < 0) or np.any(size <= 0):
        raise ValueError('expected unmodified boxes from the original scales')
    origin = np.arange(n), source.argmax(1)
    visible = np.clip((size-8.)/16., 0., 1.)
    for array in (iou, support, visible):
        array[origin] = 0.
    iou.sort(1)
    support.sort(1)
    native = size[:, 0]
    side = det[:, 4:]-det[:, 2:4]
    pixel = side.min(1)
    p = det[:, 1].clip(1e-5, 1.-1e-5)
    repeats = (iou >= .5).sum(1)
    # Restrict the physical conversion to strict 2:1 panoramas. Relative
    # horizontal support is cos(latitude) at the vertical center of a box.
    erp = np.full(n, float(w == 2*h))
    latitude = np.pi*((det[:, 3]+det[:, 5])/(2*h)-.5)*erp
    contraction = np.maximum(np.cos(latitude), .05)
    angular = np.minimum(side[:, 0]*contraction, side[:, 1])
    distortion = 1.-contraction
    x = np.column_stack((
        np.ones(n), np.log(p/(1.-p)), p,
        np.log2(native/16.).clip(-4., 4.), np.log2(side.max(1)/pixel).clip(0., 5.),
        np.log2(size[origin]/native), np.log2(pixel/native), visible.sum(1),
        repeats, iou[:, -1], iou[:, -2], support[:, -1], support[:, -2], rival,
        erp, distortion, np.log2(pixel/angular), distortion*repeats))
    if not np.isfinite(x).all() or x.shape != (n, len(COLUMNS)):
        raise ValueError('malformed quality inputs')
    return x


def load_table(path, expected=None):
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    rec = json.loads(raw)
    if ((expected and expected != digest) or rec['train_sha256'] != TRAIN_SHA or
            rec['reference_sha256'] != REFERENCE or rec['images'] != 2865 or
            rec['columns'] != list(COLUMNS) or set(rec['delta']) != set(MODES)):
        raise ValueError('wrong calibration inputs')
    table = {}
    for key in MODES:
        a = np.asarray(rec['delta'][key], dtype=float)
        stop = ENDS['repeat' if key == 'loose' else key]
        if a.shape != (len(COLUMNS),) or not np.isfinite(a).all() or np.any(a[stop:]):
            raise ValueError('invalid correction vector')
        table[key] = a
    return table, digest


def rank(det, x, coef):
    """Use the residual log odds beyond a score-only fit, with bounded influence."""
    if x.shape != (len(det), len(COLUMNS)) or np.shape(coef) != (len(COLUMNS),):
        raise ValueError('quality coefficient mismatch')
    if not np.isfinite(coef).all() or not np.isfinite(x).all():
        raise ValueError('nonfinite coefficient or features')
    short = 16.*np.exp2(x[:, COLUMNS.index('log_short')])
    weight = np.clip((56.-short)/32., 0., 1.)
    delta = np.clip(x @ coef, -np.log(3.), np.log(3.))*weight
    use = delta != 0.
    out = det.copy()
    # Keep the detector floor and candidate set unchanged.
    odds = np.exp(delta[use])
    p = (out[use, 1]-.01)/.99
    out[use, 1] = .01+.99*p*odds/(1.-p+p*odds)
    return out[np.argsort(-out[:, 1], kind='stable')]
