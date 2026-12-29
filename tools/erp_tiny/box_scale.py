"""Allocate the two-scale and three-scale predictions by projected object size."""
import numpy as np

try:
    from .consensus import branches, pairs
    from .fusion import nms
    from .stability import short_side
except ImportError:
    from consensus import branches, pairs
    from fusion import nms
    from stability import short_side


def amount(rows, w, h, mode):
    if mode == 'equal':
        return np.full(len(rows), .5)
    if mode != 'size':
        raise ValueError('expected equal or size mode')
    # The smallest ordinary P2 anchor spans 32 pixels. Increase the weight of
    # the second detail view when the first cannot cover even half an anchor.
    lower = branches(w, h)[0]
    short = short_side(rows[:, 2:], w, h, lower)
    return np.clip((32.-short)/16., 0., 1.)


def combine(primary, extended, w, h, mode):
    """Keep primary detections and add supplementary evidence only once per match."""
    if not branches(w,h):
        return primary.copy()
    i, j = pairs(primary, extended)
    left, right = primary.copy(), extended.copy()
    if len(i):
        # Matched box centers or boundaries can disagree. Use the same pixel
        # support for confidence and all four coordinates, preserving valid boxes.
        ratio = .5 * (amount(left[i], w, h, mode) + amount(right[j], w, h, mode))
        left[i, 1:] += ratio[:, None] * (right[j, 1:]-left[i, 1:])
    remaining = np.ones(len(right), bool)
    remaining[j] = False
    right = right[remaining]
    right[:, 1] *= amount(right, w, h, mode)
    return nms(np.concatenate([left, right]))
