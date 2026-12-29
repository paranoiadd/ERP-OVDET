"""Refine only the coordinates of small detections with reciprocal cross-scale support."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .consensus import pairs, scale
    from .fusion import intersection
    from .quality import REFERENCE
    from .scene import TRAIN_SHA
    from .stability import short_side
except ImportError:
    from consensus import pairs, scale
    from fusion import intersection
    from quality import REFERENCE
    from scene import TRAIN_SHA
    from stability import short_side

COLUMNS = ('bias', 'score_advantage', 'log_zoom_ratio', 'log_span', 'axis_ratio',
           'overlap', 'other_scales', 'angular_compression', 'compression_zoom')
ENDS = {'flat': 7, 'sphere': len(COLUMNS)}


def displacement(anchor, alternative):
    """Use center shift in object units and relative log extent for each axis."""
    side = anchor[..., 2:] - anchor[..., :2]
    size = alternative[..., 2:] - alternative[..., :2]
    if np.any(side <= 0) or np.any(size <= 0):
        raise ValueError('degenerate box')
    shift = (alternative[..., :2] - anchor[..., :2] + .5*(size-side))/side
    return np.stack((shift, np.log(size/side)), axis=-2)


def support(det, raw, views, w, h):
    """Match before any coordinate changes so neighboring instances cannot share a vote."""
    if len(views) != 3 or views[0] != 'native' or len(set(views)) != 3 or len(raw) != 3:
        raise ValueError('expected native and two distinct detail views')
    n = len(det)
    boxes = np.repeat(det[:, None, 2:], 3, axis=1)
    origin = np.full((n, 3), -1.)
    scores = np.zeros_like(origin)
    iou = np.zeros_like(origin)
    for k, rows in enumerate(raw):
        i, j = pairs(det, rows)
        if not len(i):
            continue
        boxes[i, k] = rows[j, 2:]
        scores[i, k] = rows[j, 1]
        same = (det[i, 2:] == rows[j, 2:]).all(1)
        origin[i[same], k] = scores[i[same], k]
        iou[i, k] = intersection(det[:, 2:], rows[:, 2:])[i, j]
    if np.any(origin.max(1) < 0):
        raise ValueError('input coordinates must still come from the raw views')
    idx = np.arange(n), origin.argmax(1)
    other = iou >= .5
    other[idx] = False
    count = other.sum(1)
    sizes = det[:, 4:] - det[:, 2:4]
    zoom = np.array([scale(key, w, h) for key in views])
    ratio = np.log2(zoom[None, :]/zoom[idx[1], None])
    # Only equidistant longitude on a complete panorama has this horizontal shortening.
    compression = np.zeros_like(sizes)
    if w == 2*h:
        phi = np.pi*((det[:, 3] + det[:, 5])/(2*h) - .5)
        compression[:, 0] = -np.log2(np.cos(phi).clip(.125, 1.))
    features = np.stack(np.broadcast_arrays(
        np.ones((n, 3, 2)), (scores - scores[idx][:, None])[:, :, None], ratio[:, :, None],
        np.log2(sizes*zoom[0]/16.).clip(-4., 4.)[:, None, :],
        np.log2(sizes/sizes[:, ::-1]).clip(-4., 4.)[:, None, :],
        (iou - .75)[:, :, None], (count-1)[:, None, None], compression[:, None, :],
        compression[:, None, :]*ratio[:, :, None]), axis=-1)
    offsets = displacement(det[:, None, 2:], boxes)
    taper = ((56.-short_side(det[:, 2:], w, h, 'native'))/32.).clip(0., 1.)
    mask = other*taper[:, None]/np.maximum(count[:, None], 1)
    pixel = scores*zoom[None, :]**2
    pixel = other*pixel*taper[:, None]/np.maximum(pixel.sum(1, keepdims=True), 1.e-12)
    return features, offsets, mask, pixel


def correction(terms, model):
    features, offsets, mask, pixel = terms
    if model is None:
        weights = pixel[:, :, None, None]
    else:
        if np.shape(model) != (2, len(COLUMNS)) or not np.isfinite(model).all():
            raise ValueError('invalid center or size model')
        # The two axes share coefficients. Only their observed geometry differs.
        fraction = np.einsum('nvap,cp->nvca', features, model)
        weights = fraction.clip(0., 1.)*mask[:, :, None, None]
    return (offsets*weights).sum(1)


def apply(det, terms, model, w, h):
    change = correction(terms, model)
    out = det.copy()
    use = (change != 0).any((1, 2))
    if not use.any():
        return out
    old = det[use, 2:]
    side = old[:, 2:]-old[:, :2]
    center = old[:, :2] + (.5+change[use, 0])*side
    half = .5*side*np.exp(change[use, 1])
    out[use, 2:4] = np.maximum(center-half, 0.)
    out[use, 4:] = np.minimum(center+half, (w, h))
    if not np.isfinite(out).all() or np.any(out[:, 4:] <= out[:, 2:4]):
        raise ValueError('invalid refined box')
    return out


def load_models(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if (data['columns'] != list(COLUMNS) or data['reference_sha256'] != REFERENCE
            or data['train_sha256'] != TRAIN_SHA or set(data['models']) != set(ENDS)):
        raise ValueError('mismatched coordinate calibration')
    models = dict(pixel=None)
    for mode, depth in ENDS.items():
        model = np.asarray(data['models'][mode], float)
        if (model.shape != (2, len(COLUMNS)) or not np.isfinite(model).all()
                or np.any(model[:, depth:] != 0.)):
            raise ValueError('invalid coefficient vector')
        models[mode] = model
    return models, sha256(raw).hexdigest()
