"""Choose a bounded detail view from source pixel dimensions and calibrate its scores."""
import numpy as np

try:
    from .size_policy import choose_size
except ImportError:
    from size_policy import choose_size


PASSES = {'native':0, 'large':1, 'double':1, 'triple':1, 'lat_focus':1, 'lat_cut':1, 'flat2':3}


def choose_detail(w, h, middle):
    if middle not in ('large', 'double', 'lat_focus', 'lat_cut', 'flat2'):
        raise ValueError('unknown middle-resolution branch')
    selected = choose_size(w, h, 'triple', skip=True)
    if selected in ('native', 'triple'):
        return selected
    return middle


def context_odds(context, coarse, detail):
    """Apply the same training-derived likelihood factor to the odds, preserving strong evidence."""
    calibrated = detail.copy()
    if len(detail):
        labels = detail[:,0].astype(int)
        if np.any(labels < 1) or np.any(labels >= len(context.usable)):
            raise ValueError('expected COCO category ids')
        q = context.weights(coarse)[labels]
        p = detail[:,1]
        calibrated[:,1] = p*q/(1-p+p*q)
    return calibrated
