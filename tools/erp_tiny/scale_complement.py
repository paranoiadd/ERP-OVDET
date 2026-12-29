"""Reconcile complementary magnifications of a single detector under a fixed Novel slot count."""
import numpy as np

try:
    from .fusion import intersection, nms
except ImportError:
    from fusion import intersection, nms


CASES = ('identity','repeat_iou','repeat','permuted','replace','joint','boxes')
PARAMS = dict(native=[1333,800],padding=.5,min_iou=.3,cap=2.,extra_weight=.5,
              max_size=40.,full_size=16.,seed=3407)


def validate(rows,w,h):
    if (w<=0 or h<=0 or rows.ndim!=2 or rows.shape[1]!=6 or not np.isfinite(rows).all() or
        np.any(rows[:,1]<0.) or np.any(rows[:,1]>1.) or np.any(rows[:,4:]<=rows[:,2:4]) or
        np.any(rows[:,2:4]<-.01) or np.any(rows[:,4:]>np.array([w,h])+.01) or
        (rows[:,0]!=np.floor(rows[:,0])).any()):
        raise ValueError('invalid scale detections')


def size_weight(rows,w,h):
    scale = min(PARAMS['native'][0]/w,PARAMS['native'][1]/h)
    short = np.min(rows[:,4:]-rows[:,2:4],axis=1)*scale
    return np.clip((PARAMS['max_size']-short)/(PARAMS['max_size']-PARAMS['full_size']),0.,1.)


def match(head,extra,w,h,padded=True):
    """Only mutually preferred same-class matches can contribute. A readout is never its own vote."""
    if not len(head) or not len(extra):
        return np.full(len(head),-1,int),np.zeros(len(head)),np.ones(len(extra),bool)
    margin = PARAMS['padding']/min(PARAMS['native'][0]/w,PARAMS['native'][1]/h) if padded else 0.
    pad = margin*np.array([-1.,-1.,1.,1.])
    iou = intersection(head[:,2:]+pad,extra[:,2:]+pad)
    iou *= head[:,0,None]==extra[None,:,0]
    partner = iou.argmax(1)
    strength = iou[np.arange(len(head)),partner]
    mutual = np.arange(len(head))==iou.argmax(0)[partner]
    good = (strength>=PARAMS['min_iou']) & mutual
    blocked = iou.max(0)>=PARAMS['min_iou']
    return np.where(good,partner,-1),np.where(good,strength,0.),~blocked


def combine(head,unused,w,h,mode,frame=0):
    """Return the updated rows in original order with new detections occupying only vacated slots."""
    if mode not in CASES:
        raise ValueError('unknown scale policy')
    validate(head,w,h)
    validate(unused,w,h)
    if len(head)>100:
        raise ValueError('too many detections')
    out = head.astype(float,copy=True)
    status = dict(confirmed=0,eligible=0,swaps=0)
    if not len(head) or not len(unused) or mode=='identity':
        return out,status
    extra = nms(unused,max_count=len(unused))
    if not len(extra):
        return out,status
    partner,agreement,unique = match(out,extra,w,h,mode!='repeat_iou')
    found = partner>=0
    status.update(confirmed=int(found.sum()),eligible=int(unique.sum()))
    if mode!='replace':
        alt = extra[partner[found]]
        contribution = np.zeros(len(out))
        confidence = np.sqrt(alt[:,1])*agreement[found]*size_weight(out[found],w,h)
        contribution[found] = confidence
        if mode=='permuted':
            # Preserve each frame's distribution of vote strengths, break correspondence.
            contribution = np.random.default_rng(PARAMS['seed']+int(frame)).permutation(contribution)
        factor = PARAMS['cap']**contribution
        out[:,1] *= factor/(1.+(factor-1.)*out[:,1])
        if mode=='boxes':
            alpha = np.minimum(.5,confidence)[:,None]
            out[found,2:] += alpha*(alt[:,2:]-out[found,2:])
    if mode in ('replace','joint','boxes'):
        offer = extra[unique].copy()
        offer[:,1] *= PARAMS['extra_weight']*size_weight(offer,w,h)
        offer = offer[offer[:,1]>.01]
        values = np.concatenate((out,offer))
        top = np.argsort(-values[:,1],kind='stable')[:len(head)]
        free = np.flatnonzero(~np.isin(np.arange(len(head)),top))
        accepted = top[top>=len(head)]
        if len(free)!=len(accepted):
            raise ValueError('different number of slots')
        out[free] = values[accepted]
        status['swaps'] = len(free)
    validate(out,w,h)
    return out,status
