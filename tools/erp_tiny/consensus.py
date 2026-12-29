"""Consecutive detail scales for a common student, with independent score and box votes."""
import numpy as np

try:
    from .geometry import canonical_short
    from .fusion import intersection
    from .size_policy import SIZES, choose_size
except ImportError:
    from geometry import canonical_short
    from fusion import intersection
    from size_policy import SIZES, choose_size


MODES = ('plain','vote','align','joint','guard')


def branches(w,h):
    best = choose_size(w,h,'triple')
    if best=='native':
        return ()
    if best=='large':
        return ('large','double')
    return ('double','triple')


def scale(key,w,h):
    width,height = SIZES[key]
    return min(width/w,height/h)


def pairs(a,b):
    """Each detection may contribute evidence to at most one other box in a crowd."""
    if not len(a) or not len(b):
        return np.empty(0,dtype=int),np.empty(0,dtype=int)
    same = a[:,None,0]==b[None,:,0]
    iou = np.where(same,intersection(a[:,2:],b[:,2:]),0.)
    j = iou.argmax(1)
    i = np.arange(len(a))
    keep = (iou[i,j]>=.5)&(iou.argmax(0)[j]==i)
    return i[keep],j[keep]


def refine(first,second,w,h,views,mode):
    if mode not in MODES or len(views)!=2 or views[0]==views[1]:
        raise ValueError('expected two different image scales and a supported policy')
    a,b = first.copy(),second.copy()
    if mode=='plain':
        return a,b
    s,t = (scale(key,w,h) for key in views)
    i,j = pairs(a,b)
    if mode in ('align','joint','guard') and len(i):
        # One feature pixel projects to a smaller area in the higher-resolution image.
        # Use the pre-vote scores. Keep large boxes in the native branch untouched.
        u = np.maximum(a[i,1],1e-6)*s**2
        v = np.maximum(b[j,1],1e-6)*t**2
        size = np.maximum(canonical_short(a[i,2:],w,h),canonical_short(b[j,2:],w,h))
        shared = (u[:,None]*a[i,2:]+v[:,None]*b[j,2:])/(u+v)[:,None]
        use = size<56
        a[i[use],2:] = shared[use]
        b[j[use],2:] = shared[use]
    if mode in ('vote','joint','guard'):
        p,q = a[i,1],b[j,1]
        a[i,1] = np.where(p>=q,p+.35*(1-p)*q,p)
        b[j,1] = np.where(q>p,q+.35*(1-q)*p,q)
    if mode=='guard':
        for det,indices,other in ((a,i,t),(b,j,s)):
            # A miss is weak evidence if the object is sub-resolution at the other scale.
            short = np.min(det[:,4:]-det[:,2:4],axis=1)*other
            detectable = np.clip((short-8)/16,0.,1.)
            detectable[indices]=0.
            p = det[:,1]
            q = 1-.5*detectable
            det[:,1] = p*q/(1-p+p*q)
    return a,b
