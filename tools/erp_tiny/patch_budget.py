"""Select CLIP requests by the original detector's outputs before encoding any crop."""
from collections import defaultdict

import numpy as np


ORDERS = ('score','uncertain','tiny','diverse','random')


def choose(image,labels,score,short,count,order):
    if (type(count) is not int or count<0 or order not in ORDERS or
            any(a.ndim!=1 or len(a)!=len(image) for a in (image,labels,score,short)) or
            np.any((score<0)|(score>1)) or not np.isfinite(score).all() or
            np.any(short<=0) or not np.isfinite(short).all()):
        raise ValueError('invalid verification budget')
    groups = defaultdict(list)
    for i,key in enumerate(image):
        groups[int(key)].append(i)
    selected = np.zeros(len(score),bool)
    priority = score if order=='score' else score*(1.-score)
    if order in ('tiny','diverse'):
        # Keep a nonzero floor so the count constraint is identical to score ranking.
        priority = priority*(1.+np.clip((48.-short)/32.,0.,1.))
    for key,indices in groups.items():
        ix = np.asarray(indices)
        if order=='random':
            rank = np.random.default_rng([3407,key]).permutation(ix)
        else:
            rank = ix[np.argsort(-priority[ix],kind='stable')]
        if order=='diverse':
            n = defaultdict(int)
            level = []
            for j in rank:
                label = int(labels[j])
                level.append(n[label])
                n[label] += 1
            rank = rank[np.argsort(level,kind='stable')]
        selected[rank[:count]] = True
    return selected


def subset(before,after,indices,mask):
    """Splice only requested confidences. Each unused result equals the detector input."""
    if len(before)!=len(after) or mask.shape!=(len(indices),) or mask.dtype!=bool:
        raise ValueError('unaligned verification entries')
    out = list(before)
    for j in indices[mask]:
        if any(before[j][k]!=after[j][k] for k in ('image_id','category_id','bbox')):
            raise ValueError('verification cannot add or move a box')
        out[j] = dict(before[j],score=after[j]['score'])
    return out
