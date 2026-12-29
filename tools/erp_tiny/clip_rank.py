"""Use only the class a detector proposed. CLIP is an optional extra encoder."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rule:
    view: str
    small: bool = False
    permutation: bool = False
    local: bool = False


RULES = {
    'original': Rule(''),
    'flat': Rule('flat'),
    'tangent': Rule('tangent'),
    'small': Rule('tangent',small=True),
    'shuffle': Rule('tangent',permutation=True),
    'erased': Rule('erased'),
    'difference': Rule('tangent',local=True),
    'local_small': Rule('tangent',local=True,small=True),
}


def margin(vectors,text,labels):
    """Log probability relative to uniform over the entire fixed vocabulary."""
    n = len(vectors)
    if (vectors.shape!=(n,512) or text.shape!=(71,512) or labels.shape!=(n,) or
            not np.issubdtype(labels.dtype,np.integer) or np.any((labels<1)|(labels>71)) or
            not np.allclose(np.linalg.norm(vectors,axis=1),1.,atol=2.e-6) or
            not np.allclose(np.linalg.norm(text,axis=1),1.,atol=2.e-6)):
        raise ValueError('expected normalized projected text and image features with one-based labels')
    z = vectors.astype(np.float64)@text.astype(np.float64).T * 100.
    z -= z.max(1,keepdims=True)
    return z[np.arange(n),labels-1]-np.log(np.exp(z).mean(1))


def permutation(labels,short,seed=3407):
    """Diagnostic only. Destroy the correspondence inside each class and scale bin."""
    order = np.arange(len(labels))
    bins = np.searchsorted([8.,16.,32.,64.],short,side='right')
    rng = np.random.default_rng(seed)
    for k in np.unique(labels):
        for b in range(5):
            ix = np.flatnonzero((labels==k)&(bins==b))
            if len(ix)>1:
                a = rng.permutation(ix)
                order[a] = np.roll(a,1)
    return order


def update(scores,labels,short,signals,method):
    policy = RULES[method]
    if (scores.ndim!=1 or short.shape!=scores.shape or labels.shape!=scores.shape or
            not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)) or
            np.any(short<=0) or not np.isfinite(short).all()):
        raise ValueError('invalid detection input')
    if not policy.view:
        return scores.copy()
    z = np.asarray(signals[policy.view],float).copy()
    if policy.local:
        z -= signals['erased']
    if policy.permutation:
        z = z[permutation(labels,short)]
    if z.shape!=scores.shape or not np.isfinite(z).all():
        raise ValueError('invalid crop evidence')
    gain = np.clip(.25*z,-np.log(2.),np.log(2.))
    if policy.small:
        gain *= np.clip((48.-short)/32.,0.,1.)
    factor = np.exp(gain)
    return scores*factor/((1.-scores)+scores*factor)


def signature(row):
    return (int(row['image_id']),int(row['category_id']),*(round(float(q),5) for q in row['bbox']))


def match_rows(queries,parents):
    """Link fused boxes only to unchanged input coordinates. No approximate IoU pairing."""
    index = {}
    for tag,items in parents.items():
        for i,r in enumerate(items):
            key = signature(r)
            if key in index and np.max(np.abs(np.subtract(r['bbox'],index[key][2])))>1.e-7:
                raise ValueError('box identity collision')
            index[key] = tag,i,r['bbox']
    tags,mapping = [],[]
    for r in queries:
        hit = index.get(signature(r))
        if hit is None or np.max(np.abs(np.subtract(r['bbox'],hit[2])))>1.e-7:
            raise ValueError('fused proposal has no unchanged visual crop')
        tags.append(hit[0])
        mapping.append(hit[1])
    return np.asarray(tags),np.asarray(mapping,int)
