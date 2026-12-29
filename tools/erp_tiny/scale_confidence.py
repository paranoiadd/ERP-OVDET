"""Hold cross-scale coordinates and slot selection fixed while testing how much a repeated score is worth."""
import numpy as np

try:
    from .scale_complement import PARAMS as P, combine, match, nms, size_weight, validate
except ImportError:
    from scale_complement import PARAMS as P, combine, match, nms, size_weight, validate


CASES = ('original','neutral','mutual','upward','shuffled')


def odds_gap(a,b):
    """Log-odds of b minus log-odds of a, including saturated detectors without infinities."""
    values = np.clip(np.asarray([a,b],float),1.e-12,1.-1.e-12)
    first,second = np.log(values)-np.log1p(-values)
    return np.clip(second-first,-2.*np.log(P['cap']),2.*np.log(P['cap']))


def evaluate(head,unused,w,h,frame=0):
    # Always compute the same selection. Changes to scores cannot alter admission or coordinates.
    full,stats = combine(head,unused,w,h,'boxes',frame)
    outputs = {name:full.copy() for name in CASES}
    if not stats['confirmed']:
        return outputs,dict(stats,retained=0,stronger=0,weaker=0)
    other = nms(unused,max_count=len(unused))
    mates,iou,_ = match(head,other,w,h)
    repeat,_ = combine(head,unused,w,h,'repeat',frame)
    admitted,_ = combine(head,unused,w,h,'joint',frame)
    same = (repeat==admitted).all(axis=1)
    if int((~same).sum())!=stats['swaps']:
        raise ValueError('unrecoverable exchange')
    selected = np.flatnonzero((mates>=0)&same)
    a = head[selected,1]
    b = other[mates[selected],1]
    # Confidence pooling uses the overlap, taper and twofold odds bound from the previous policy.
    shift = .5*size_weight(head[selected],w,h)*iou[selected]*odds_gap(a,b)
    variants = dict(neutral=np.zeros_like(shift),mutual=shift,upward=np.maximum(0.,shift),
                    shuffled=np.random.default_rng(P['seed']+int(frame)).permutation(shift))
    for name,delta in variants.items():
        factor = np.exp(delta)
        value = a*factor/(1.+a*(factor-1.))
        outputs[name][selected,1] = np.clip(value,0.,1.)
        validate(outputs[name],w,h)
    return outputs,dict(stats,retained=int(len(a)),stronger=int((b>a).sum()),weaker=int((b<a).sum()))
