"""Rank a fixed set of detections by independent evidence from the other scales."""
import numpy as np

try:
    from .consensus import pairs
    from .geometry import canonical_short
    from .size_policy import SIZES
except ImportError:
    from consensus import pairs
    from geometry import canonical_short
    from size_policy import SIZES


MODES = ('binary', 'overlap', 'visible')


def short_side(boxes, w, h, key):
    limit_w, limit_h = SIZES[key]
    f = min(limit_w / w, limit_h / h)
    scales = [int(w * f + .5) / w, int(h * f + .5) / h]
    return np.min((boxes[:, 2:] - boxes[:, :2]) * scales, axis=1)


def evidence(det, raw, views, w, h, mode):
    """One vote per view. The exact source box itself is never evidence of repeatability."""
    if mode not in MODES or len(raw) != len(views) or len(views) != len(set(views)) or len(raw) < 2:
        raise ValueError('expected independent views and a supported scoring rule')
    if not len(det):
        return np.empty(0), np.empty(0)
    agreements = np.zeros((len(det), len(raw)))
    observed = np.ones_like(agreements)
    source = np.full_like(agreements, -1.)
    for k, (view, rows) in enumerate(zip(views, raw)):
        size = short_side(det[:, 2:], w, h, view)
        if mode == 'visible':
            observed[:, k] = np.clip((size - 8.) / 16., 0., 1.)
        i, j = pairs(det, rows)
        if not len(i):
            continue
        a, b = det[i, 2:], rows[j, 2:]
        equal = (a == b).all(1)
        source[i[equal], k] = rows[j[equal], 1]
        overlap = np.prod(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), axis=1)
        union = np.prod(a[:, 2:] - a[:, :2], axis=1) + np.prod(b[:, 2:] - b[:, :2], axis=1) - overlap
        iou = np.clip(overlap / union, .5, 1.)
        agreements[i, k] = 1. if mode == 'binary' else np.clip(2. * iou - 1., 0., 1.)
        # A match is informative even if the object projects to very few pixels.
        observed[i, k] = 1.
    if np.any(source.max(1) < 0):
        raise ValueError('use the unmodified predictions before any coordinate averaging')
    origin = np.arange(len(det)), source.argmax(1)
    observed[origin] = 0.
    agreements[origin] = 0.
    return agreements.sum(1), (observed - agreements).sum(1)


def rerank(det, raw, views, w, h, mode):
    """Only the scores and their order change. Preserve the shared per-image detection budget."""
    support, failures = evidence(det, raw, views, w, h, mode)
    out = det.copy()
    if not len(out):
        return out
    size = canonical_short(det[:, 2:], w, h)
    strength = np.clip((56. - size) / 32., 0., 1.)
    odds = ((1. + support) / (1. + failures)) ** strength
    use = odds != 1.
    # Rescale above the operating floor. A negative vote cannot remove a candidate.
    p = (det[use, 1] - .01) / .99
    q = odds[use]
    out[use, 1] = .01 + .99 * p * q / (1. - p + p * q)
    return out[np.argsort(-out[:, 1], kind='stable')]
