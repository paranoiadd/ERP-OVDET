"""Fuse two whole panoramas with a fine horizontal view of known spatial support."""
from dataclasses import dataclass
import numpy as np

try:
    from .box_policy import adjust
    from .fusion import intersection, merge
    from .geometry import Window
    from .horizon import Strip, high_resolution, layout
    from .quality import COLUMNS, features, rank, vote
    from .size_policy import SIZES
    from .stability import short_side
except ImportError:
    from box_policy import adjust
    from fusion import intersection, merge
    from geometry import Window
    from horizon import Strip, high_resolution, layout
    from quality import COLUMNS, features, rank, vote
    from size_policy import SIZES
    from stability import short_side

SHAPES = {'full': None, 'band': 'combo_band30', 'thin': 'combo_thin30'}
ROUTED = {'resfull':'combo_source_full','resthin':'combo_source_budget'}
BUDGET = {'budget_band':'combo_source_band','budget_thin':'combo_source_budget'}
MODES = ('pair', 'vote', 'box', 'joint', 'visible')
VIEWS = ('native', 'double', 'triple')


@dataclass(frozen=True)
class Policy:
    shape: str
    mode: str

    @property
    def middle(self):
        return self.mode != 'pair'

    @property
    def boxes(self):
        return self.mode != 'vote'

    @property
    def scores(self):
        return self.mode in ('joint', 'visible')

    def has_middle(self, w, h):
        # Use a second whole view only when the final strip costs at most the 3x band.
        return self.middle and not (self.shape in BUDGET and high_resolution(w,h))

    def specs(self, w, h):
        if w <= 0 or h <= 0:
            raise ValueError('positive source dimensions required')
        if self.shape in ROUTED:
            return (layout(w,h,ROUTED[self.shape]),)
        key = BUDGET[self.shape] if self.shape in BUDGET else SHAPES[self.shape]
        fine = layout(w, h, key) if key else full(w, h, 'triple')
        return (full(w, h, 'double'), fine) if self.has_middle(w,h) else (fine,)


PROFILES = {'combo_nested_'+shape+'_'+mode: Policy(shape, mode)
            for shape in SHAPES for mode in MODES
            if not (shape == 'full' and mode in ('pair', 'visible'))}
PROFILES.update({'combo_nested_'+shape+'_pair':Policy(shape,'pair') for shape in ROUTED})
PROFILES.update({'combo_nested_'+shape+'_'+mode:Policy(shape,mode)
                 for shape,mode in (('budget_band','joint'),('budget_band','box'),('budget_thin','joint'))})


def full(w, h, scale):
    # Match the standard long-side and short-side bounds used by mmcv.imrescale.
    if min(w,h) <= 0:
        raise ValueError('positive source dimensions required')
    a, b = SIZES[scale]
    s = min(max(a,b)/max(w,h), min(a,b)/min(w,h))
    return Strip(Window(0,0,w,h,w,h,False), int(w*s+.5), int(h*s+.5))


def visible_features(det, raw, w, h, strip):
    """Remove an unobservable opportunity for a repeat from the original feature vector."""
    x = features(det, raw, VIEWS, w, h)
    roi = strip.roi
    if not len(det) or (roi.y == 0 and roi.height == h):
        return x
    local = det[:,2:].copy()
    local[:,[1,3]] -= roi.y
    _, inside = roi.restore(local, margin=2/strip.scale[1])
    unobserved = ~inside
    # A detection touching the cut may still have a genuine, slightly smaller
    # partner. Preserve its evidence, and never subtract a box's own view.
    if len(raw[-1]) and unobserved.any():
        indices = np.flatnonzero(unobserved)
        edge = det[indices]
        same = edge[:,None,0] == raw[-1][None,:,0]
        overlap = intersection(edge[:,2:], raw[-1][:,2:])
        unobserved[indices] = ~np.any(same & (overlap >= .5), axis=1)
    if unobserved.any():
        span = short_side(det[unobserved,2:], w, h, 'triple')
        k = COLUMNS.index('visible')
        x[unobserved,k] -= np.clip((span-8.)/16., 0., 1.)
        if np.min(x[:,k]) < -1e-8:
            raise ValueError('removed an unavailable scale twice')
        x[:,k] = np.maximum(0., x[:,k])
    return x


def fuse(policy, raw, w, h, model=None, score_model=None):
    """Use original evidence for both correction heads, with the same 100-box limit."""
    if policy not in PROFILES.values() or len(raw) != 2+int(policy.has_middle(w,h)):
        raise ValueError('unexpected coverage policy or observation count')
    if (model is not None) != policy.boxes or (score_model is not None) != policy.scores:
        raise ValueError('wrong frozen calibration tables')
    if not policy.has_middle(w,h):
        det = merge(*raw, w, h, 'support')
        if policy.shape in BUDGET or (policy.shape in ROUTED and high_resolution(w,h)):
            # Calibration was fitted only through 3x. A 4.5x view uses the raw box.
            return det
        return adjust(det, raw, ('native','triple'), w, h, model)
    det = vote(raw, VIEWS, w, h)
    if not policy.boxes:
        return det
    out = adjust(det, raw, VIEWS, w, h, model)
    if not policy.scores:
        return out
    x = (visible_features(det, raw, w, h, policy.specs(w,h)[-1]) if policy.mode == 'visible'
         else features(det, raw, VIEWS, w, h))
    return rank(out, x, score_model)
