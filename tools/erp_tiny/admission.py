"""Reconsider suppressed-by-count candidates without adding a view or exceeding 100 boxes."""
from dataclasses import dataclass

import numpy as np

try:
    from .box_policy import adjust
    from .consensus import refine
    from .fusion import intersection, nms
    from .geometry import canonical_short
    from .horizon import high_resolution
    from .nested import BUDGET, ROUTED, VIEWS, fuse
except ImportError:
    from box_policy import adjust
    from consensus import refine
    from fusion import intersection, nms
    from geometry import canonical_short
    from horizon import high_resolution
    from nested import BUDGET, ROUTED, VIEWS, fuse


@dataclass(frozen=True)
class Admission:
    sector: bool = False
    extra: bool = True
    protected: bool = False
    competition: str = 'none'


SETTINGS = {
    'original': Admission(False,False),
    'sector_only': Admission(True,False),
    'late': Admission(),
    'sector_late': Admission(True),
    'protected': Admission(True,True,True),
    'classes': Admission(True,True,False,'class'),
    'neighborhood': Admission(True,True,False,'local'),
    'novel_neighborhood': Admission(True,True,True,'local'),
}


def candidates(raw,w,h):
    """Apply the original support vote and NMS, delaying only the final count cutoff."""
    if len(raw)==3:
        detail = np.concatenate(refine(*raw[1:],w,h,VIEWS[1:],'vote'))
    elif len(raw)==2:
        detail = raw[1].copy()
    else:
        raise ValueError('expected one or two additional scales')
    a = raw[0].copy()
    if not len(detail):
        return a
    detail[:,1] *= np.clip((56.-canonical_short(detail[:,2:],w,h))/32.,0.,1.)
    if len(a):
        overlap = intersection(detail[:,2:],a[:,2:])>=.5
        same = overlap & (detail[:,None,0]==a[None,:,0])
        strength = (same*a[None,:,1]).max(1)
        scores = detail[:,1]
        detail[:,1] = np.where((scores>=strength)&(strength>0),
                               scores+.35*(1.-scores)*strength,scores)
        # The original support rule uses the updated detail confidence for the reverse vote.
        other = (same*detail[:,None,1]).max(0)
        a[:,1] += np.where(a[:,1]>other,.35*(1.-a[:,1])*other,0.)
    return nms(np.concatenate((a,detail)),max_count=len(a)+len(detail))


def expand(policy,raw,w,h,model,quality):
    """Do not change the calibrated head, even if extra rows compete for a view match."""
    if policy.mode not in ('joint','box','pair') or not policy.boxes:
        raise ValueError('unsupported parent')
    first = fuse(policy,raw,w,h,model,quality)
    all_rows = candidates(raw,w,h)
    if len(first)!=min(len(all_rows),100):
        raise ValueError('wrong detector budget')
    extra = all_rows[100:]
    if len(extra):
        if policy.has_middle(w,h):
            extra = adjust(extra,raw,VIEWS,w,h,model,quality)
        elif not (policy.shape in BUDGET or (policy.shape in ROUTED and high_resolution(w,h))):
            extra = adjust(extra,raw,('native','triple'),w,h,model)
    return first,extra


def priority(boxes,w,h,mode):
    """Reduce competition among higher-ranked detections of the same type at selection only."""
    if mode=='none':
        return boxes[:,1].copy()
    if mode not in ('local','class') or min(w,h)<=0:
        raise ValueError('unknown admission heuristic')
    pos = np.argsort(-boxes[:,1],kind='stable')
    category = boxes[pos,0]
    earlier = np.tril(category[:,None]==category[None,:],k=-1)
    if mode=='local':
        x = ((boxes[pos,2]+boxes[pos,4])/(2.*w)).clip(0.,1.)
        delta = np.abs(x[:,None]-x[None,:])
        if w==2*h:
            delta = np.minimum(delta,1.-delta)
        # Smooth support within 45 degrees for a full panorama.
        count = (earlier*np.clip(1.-8.*delta,0.,1.)).sum(1)
    else:
        count = earlier.sum(1)
    weight = np.empty(len(pos))
    weight[pos] = 1./np.sqrt(1.+count)
    return weight*boxes[:,1]


def select(head,extra,w,h,novel,method):
    """Return indices into the combined bank. Keep within-class score ties stable."""
    if len(head)>100 or (len(extra) and len(head)!=100) or method not in SETTINGS.values():
        raise ValueError('unexpected prefix length or policy')
    n = len(head)
    if not method.extra or not len(extra):
        return np.arange(n)
    rows = np.concatenate((head,extra))
    eligible = np.ones(len(rows),bool)
    reserved = np.zeros(len(rows),bool)
    if method.protected:
        eligible = np.isin(rows[:,0],tuple(novel))
        reserved[:n] = ~eligible[:n]
    score = priority(rows,w,h,method.competition)
    valid = np.flatnonzero(eligible)
    order = np.argsort(-score[valid],kind='stable')
    reserved[valid[order[:n-int(reserved.sum())]]] = True
    ids = np.flatnonzero(reserved)
    if len(ids)!=n:
        raise ValueError('row count changed')
    return ids
