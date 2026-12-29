"""Apply frozen Base calibration after NMS in the original panorama coordinates."""
import numpy as np

try:
    from .box_vote import apply, support
    from .quality import features, rank
except ImportError:
    from box_vote import apply, support
    from quality import features, rank

PROFILES = {
    'combo_multi_box_flat': dict(adaptive='adjacent', policy='support', consensus='vote', box_mode='flat'),
    'combo_multi_box_sphere': dict(adaptive='adjacent', policy='support', consensus='vote', box_mode='sphere'),
    'combo_multi_box_joint': dict(adaptive='adjacent', policy='support', consensus='vote', box_mode='flat',
                                  quality='repeat'),
    'combo30_box_flat': dict(scale=(3999,2400), policy='support', box_mode='flat'),
    'combo30_box_sphere': dict(scale=(3999,2400), policy='support', box_mode='sphere'),
}


def adjust(det, raw, views, w, h, model, score_model=None):
    """Fit on three views. With only native and triple, the absent 2x slot contributes zero."""
    if len(raw)!=len(views):
        raise ValueError('mismatched observations')
    if tuple(views)==('native','triple'):
        if score_model is not None:
            raise ValueError('quality model expects both detail views')
        raw = raw[0], np.empty((0,6),float), raw[1]
        views = ('native','double','triple')
    elif tuple(views) not in (('native','large','double'),('native','double','triple')):
        raise ValueError('unsupported view selection')
    terms = support(det,raw,views,w,h)
    out = apply(det,terms,model,w,h)
    if score_model is not None:
        # Match against the original coordinates. The revised boxes need not occur in any source.
        out = rank(out,features(det,raw,views,w,h),score_model)
    return out
