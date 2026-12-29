"""Use bounded visual evidence before the output limit. No ground truth or detector internals."""
from dataclasses import dataclass

import numpy as np

try:
    from .patch_value import LIMIT, lookup
except ImportError:
    from patch_value import LIMIT, lookup


@dataclass(frozen=True)
class Choice:
    count: str
    priority: str = 'score'
    fix: str = 'raw'
    locked: bool = False


CHOICES = {
    'original': Choice('zero'),
    'after': Choice('slots',locked=True),
    'all': Choice('all'),
    'equal': Choice('slots'),
    'after4': Choice('four','tiny',locked=True),
    'before4': Choice('four','tiny'),
    'before4_center': Choice('four','value','center'),
    'before4_value': Choice('four','value','fill'),
    'equal_value': Choice('slots','value','fill'),
}


def topk(scores, slots):
    if scores.ndim!=1 or not 0<=slots<=len(scores) or not np.isfinite(scores).all():
        raise ValueError('invalid selection')
    return np.sort(np.argsort(-scores,kind='stable')[:slots])


def bounded(scores, gain):
    gain = np.asarray(gain,float)
    if (gain.shape!=scores.shape or (np.abs(gain)>LIMIT).any() or not np.isfinite(gain).all()
            or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1))):
        raise ValueError('unbounded verification')
    result = scores.astype(float,copy=True)
    mask = gain!=0
    odds = scores[mask]*np.exp(gain[mask])
    result[mask] = odds/(1.-scores[mask]+odds)
    return result


def exact(scores, slots, query, step=4):
    """Return the same final top k as a full scan, skipping provably irrelevant rows."""
    if type(step) is not int or step<1:
        raise ValueError('invalid verification batch')
    n = len(scores)
    upper = bounded(scores,np.full(n,LIMIT))
    topk(scores,slots)
    if not slots:
        return np.empty(0,int),np.empty(0,float),np.empty(0,int)
    # Descending upper bound. On a tie take exactly the stable input order.
    order = np.argsort(-upper,kind='stable')
    verified = np.full(n,-1.)
    start, stop = 0, slots
    while True:
        chosen = order[start:stop]
        verified[chosen] = bounded(scores[chosen],query(chosen))
        keep = topk(verified,slots)
        # Process a tie conservatively. The earlier original row can win.
        if stop==n or upper[order[stop]]<verified[keep].min():
            return keep,verified[keep],order[:stop]
        start, stop = stop, min(n,stop+step)


def request(labels, scores, short, slots, policy, table):
    """Fix the request before observing image features."""
    if (policy not in CHOICES.values() or labels.shape!=scores.shape or short.shape!=scores.shape
            or not np.isfinite(short).all() or np.any(short<=0)):
        raise ValueError('invalid budget inputs')
    fixed = topk(scores,slots)
    mean = np.zeros(len(scores))
    if not slots or policy.count=='zero':
        return np.empty(0,int),mean
    if policy.count=='all':
        return np.arange(len(scores)),mean
    if policy.priority=='score':
        return fixed,mean
    weight = 1.+np.clip((48.-short)/32.,0.,1.)
    k = min(slots,4) if policy.count=='four' else slots
    if policy.priority=='tiny':
        # The locked and unlocked controls observe exactly the same crops.
        priority = scores*(1.-scores)*weight
        return fixed[topk(priority[fixed],k)],mean
    stats = lookup(table,labels,scores,short)
    return topk(stats[:,-1]*weight,k),stats[:,0]


def choose(labels, scores, short, slots, method, query, table=None):
    policy = CHOICES[method]
    asked,mean = request(labels,scores,short,slots,policy,table)
    gain = mean.copy() if policy.fix=='fill' else np.zeros(len(scores))
    if len(asked):
        observed = np.asarray(query(asked),float)
        if observed.shape!=asked.shape or np.any(np.abs(observed)>LIMIT):
            raise ValueError('invalid verification response')
        if policy.fix=='center':
            observed = np.clip(observed-mean[asked],-LIMIT,LIMIT)
        gain[asked] = observed
    result = bounded(scores,gain)
    keep = topk(scores if policy.locked else result,slots)
    return keep,result[keep],asked
