"""Choose a few frozen visual checks before reading their pixels, using training-only statistics."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


EDGES = dict(score=[.025,.05,.1,.2,.4,.7],short=[8.,16.,32.,64.])
LIMIT = float(np.log(2.))
PARAMS = dict(edges=EDGES,prior_examples=32,limit=LIMIT)
COLS = ('expected','variance','quality','slope','value')


@dataclass(frozen=True)
class Policy:
    budget: int
    priority: str
    correction: str


# Hold selection fixed when comparing corrections. Hold the correction fixed for priorities.
POLICIES = {
    'zero': Policy(0,'tiny','raw'),
    'expected': Policy(0,'tiny','fill'),
    'tiny4': Policy(4,'tiny','raw'),
    'center4': Policy(4,'tiny','center'),
    'fill4': Policy(4,'tiny','fill'),
    'value4': Policy(4,'value','fill'),
    'value8': Policy(8,'value','fill'),
    'value_center4': Policy(4,'value','center'),
    'random4': Policy(4,'random','fill'),
}


def bins(labels,score,short,vocabulary):
    if (any(a.shape!=(len(score),) for a in (labels,score,short))
            or labels.dtype.kind not in 'iu' or not np.isin(labels,vocabulary).all()
            or not np.isfinite(score).all() or not np.isfinite(short).all()
            or np.any((score<0)|(score>1)) or np.any(short<=0)):
        raise ValueError('invalid verification input')
    return (np.searchsorted(vocabulary,labels),np.searchsorted(EDGES['short'],short,'right'),
            np.searchsorted(EDGES['score'],score,'right'))


def fit(labels,score,short,evidence,quality):
    """Estimate the variance of a proxy quality prediction explained by the crop signal."""
    if (not len(labels) or any(a.shape!=labels.shape or not np.isfinite(a).all() for a in (quality,evidence))
            or np.any((quality<0)|(quality>1)) or np.any(np.abs(evidence)>LIMIT+1.e-12)):
        raise ValueError('invalid training signal')
    vocab = np.unique(labels)
    key = bins(labels,score,short,vocab)
    moments = np.stack((evidence,evidence**2,quality,evidence*quality),axis=1)
    shape = (len(vocab),len(EDGES['short'])+1,len(EDGES['score'])+1)
    count,totals = np.zeros(shape,int),np.zeros((*shape,4))
    np.add.at(count,key,1)
    np.add.at(totals,key,moments)
    # Empty scale-score groups fall back to global moments. Rare classes shrink to their group.
    n = count[...,None]
    group = (totals.sum(0)+moments.mean(0))/(n.sum(0)+1.)
    reg = PARAMS['prior_examples']
    mean,square,hit,joint = np.moveaxis((totals+reg*group)/(n+reg),-1,0)
    var = np.maximum(0.,square-mean**2)
    cov = np.maximum(0.,joint-mean*hit)
    slope = cov/np.maximum(var,1.e-8)
    value = cov*slope
    table = np.stack((mean,var,hit,slope,value),-1)
    return dict(novel=vocab.tolist(),rows=len(labels),counts=count.tolist(),table=table.tolist())


def lookup(model,labels,score,short):
    novel = np.asarray(model['novel'])
    key = bins(labels,score,short,novel)
    values = np.asarray(model['table'],float)
    if (not np.all(np.diff(novel)>0) or values.shape!=(len(novel),len(EDGES['short'])+1,
            len(EDGES['score'])+1,len(COLS)) or not np.isfinite(values).all()
            or np.any(np.abs(values[...,0])>LIMIT+1.e-12) or np.any(values[...,1:]<0)):
        raise ValueError('wrong verification table')
    return values[key]


def request(images,labels,score,short,table,policy):
    if (policy not in POLICIES.values() or images.shape!=labels.shape or images.dtype.kind not in 'iu'
            or np.any(images<0)):
        raise ValueError('invalid request')
    cues = lookup(table,labels,score,short)
    weight = 1.+np.clip((48.-short)/32.,0.,1.)
    priority = (cues[:,-1] if policy.priority=='value' else score*(1.-score))*weight
    mask = np.zeros(len(score),bool)
    ids = np.argsort(images,kind='stable')
    for group in np.split(ids,np.flatnonzero(np.diff(images[ids]))+1):
        if not len(group) or not policy.budget:
            continue
        if policy.priority=='random':
            rank = np.random.default_rng([3407,int(images[group[0]])]).permutation(group)
        else:
            rank = group[np.argsort(-priority[group],kind='stable')]
        mask[rank[:policy.budget]] = True
    return mask,cues[:,0]


def verify(images,labels,score,short,table,mode,query):
    """The only callback that may access an image sees selected row indices exclusively."""
    policy = POLICIES[mode]
    mask,expected = request(images,labels,score,short,table,policy)
    gain = expected.copy() if policy.correction=='fill' else np.zeros(len(score))
    if mask.any():
        observed = np.asarray(query(np.flatnonzero(mask)),float)
        if (observed.shape!=(mask.sum(),) or not np.isfinite(observed).all()
                or np.any(np.abs(observed)>LIMIT+1.e-12)):
            raise ValueError('invalid returned crop evidence')
        if policy.correction=='center':
            observed = (observed-expected[mask]).clip(-LIMIT,LIMIT)
        gain[mask] = observed
    result = score.astype(float,copy=True)
    used = gain!=0
    adjusted = score[used]*np.exp(gain[used])
    result[used] = adjusted/(1.-score[used]+adjusted)
    return result,mask


def load(path,expected,text):
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    if (sha256(raw).hexdigest()!=expected or doc['text']!=text or doc['params']!=PARAMS
            or doc['columns']!=list(COLS) or doc['model']['rows']!=60201 or len(doc['model']['novel'])!=18
            or sum(np.asarray(doc['model']['counts']).flat)!=60201
            or any(sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()!=v
                   for k,v in doc['code'].items())):
        raise ValueError('unverified crop priority')
    return doc['model']
