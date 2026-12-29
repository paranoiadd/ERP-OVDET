"""One native ERP and two full-width strips. Match in the original image coordinates."""
from dataclasses import dataclass
import numpy as np

try:
    from .consensus import pairs
    from .fusion import intersection, merge
    from .horizon import layout
except ImportError:
    from consensus import pairs
    from fusion import intersection, merge
    from horizon import layout


@dataclass(frozen=True)
class StripPair:
    broad: str
    mode: str

    def specs(self, w, h):
        return layout(w,h,'combo_thin30'), layout(w,h,self.broad)


MODES = ('union', 'vote', 'box', 'miss', 'joint', 'blind', 'rival')
PROFILES = {'combo_twostrip_'+tag+'_'+mode: StripPair(broad,mode)
            for tag,broad in [('fixed','combo_band30'),('routed','combo_source_band')]
            for mode in MODES}


def opportunity(det, other):
    """A detection outside the other crop cannot be contradicted by a missing match."""
    roi = other.roi
    local = det[:,2:].copy()
    local[:,[1,3]] -= roi.y
    _, full = roi.restore(local,margin=2/other.scale[1])
    span = ((det[:,4:]-det[:,2:4])*np.asarray(other.scale)).min(axis=1)
    return full*np.clip((span-8.)/16.,0.,1.)


def discount(det, other, spec, mode):
    if not len(det):
        return
    chance = np.ones(len(det)) if mode=='blind' else opportunity(det,spec)
    # A crowded view can contain a same-class overlap without a reciprocal match.
    # Count this as evidence of presence but never let it move two neighbors.
    positive = np.zeros(len(det))
    rival = np.zeros(len(det))
    if len(other):
        overlap = intersection(det[:,2:],other[:,2:]) >= .5
        same = det[:,None,0] == other[None,:,0]
        positive = ((overlap & same)*other[None,:,1]).max(1)
        rival = ((overlap & ~same)*other[None,:,1]).max(1)
    # A truncated list says less about a low-scoring box than an unsaturated one.
    floor = float(other[:,1].min()) if len(other)==100 else 0.
    evidence = np.maximum(0.,det[:,1]-floor)
    det[:,1] -= .5*chance*evidence*(positive==0)
    if mode=='rival':
        det[:,1] *= 1.-.5*chance*np.maximum(rival-positive,0.)


def fuse_strips(policy, raw, w, h):
    """Keep the native policy, top 100 and class-aware NMS fixed across controls."""
    if policy not in PROFILES.values() or len(raw)!=3:
        raise ValueError('expected native, thin and broad observations')
    coarse,x,y = raw
    if any(v.ndim!=2 or v.shape[1]!=6 or not np.issubdtype(v.dtype,np.floating) for v in raw):
        raise ValueError('rows must be floating class, score, xyxy')
    a,b = x.copy(),y.copy()
    mode = policy.mode
    if mode!='union':
        first,second = policy.specs(w,h)
        i,j = pairs(x,y)
        if mode in ('miss','joint','blind','rival'):
            discount(a,y,second,mode)
            discount(b,x,first,mode)
        if len(i):
            p,q = x[i,1],y[j,1]
            # Same score vote as the existing consecutive-scale ablation.
            a[i,1] += .35*(1.-p)*q*(p>=q)
            b[j,1] += .35*(1.-q)*p*(q>p)
            if mode in ('box','joint','blind','rival'):
                # A resampled view cannot create more independent source pixels.
                u = p*np.minimum(first.scale,1.).prod()
                v = q*np.minimum(second.scale,1.).prod()
                box = (u[:,None]*x[i,2:]+v[:,None]*y[j,2:])/(u+v)[:,None]
                a[i,2:] = box
                b[j,2:] = box
    return merge(coarse,np.concatenate((a,b)),w,h,'support')
