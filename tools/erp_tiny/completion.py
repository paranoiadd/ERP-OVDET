"""Test whether a wrong-class small detection can supply an otherwise absent label."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .fusion import intersection
    from .geometry import canonical_short
except ImportError:
    from fusion import intersection
    from geometry import canonical_short


# One conditional table per proposal category, target category and cue bin.
# Cues distinguish faint spatial evidence from another instance elsewhere.
PARAMS = dict(side=32,weak_iou=.20,exclude_iou=.50,score=.1,prior=128,conditional=64)
N_BINS = 12
MODES = ('original','transition','joint','shuffle','forced','forced_shuffle')


@dataclass(frozen=True)
class Opportunities:
    donor: np.ndarray
    category: np.ndarray
    eligible: np.ndarray
    bins: np.ndarray


def opportunities(det,pool,novel,w,h):
    """Never add a class already localized in one of the views or the final output."""
    if (min(w,h)<=0 or any(r.ndim!=2 or r.shape[1]!=6 or not np.isfinite(r).all() or
            np.any((r[:,1]<0)|(r[:,1]>1)) or np.any(r[:,4:]<=r[:,2:4]) or
            np.any((r[:,0]<1)|(r[:,0]>71)|(r[:,0]!=r[:,0].astype(int))) for r in (det,pool)) or
            len(det)>100 or len(novel)!=len(set(novel))):
        raise ValueError('invalid inputs for alternative labels')
    short = canonical_short(det[:,2:],w,h)
    donor = np.flatnonzero(short<PARAMS['side'])
    rows = det[donor]
    full = np.concatenate((det,pool))
    overlap = intersection(rows[:,2:],full[:,2:])
    shape = len(rows),len(novel)
    eligible,context = np.ones(shape,bool),np.zeros(shape,int)
    for c,k in enumerate(novel):
        mask = full[:,0]==k
        if not mask.any():
            continue
        affinity = overlap[:,mask]
        eligible[:,c] = affinity.max(1)<PARAMS['exclude_iou']
        context[:,c] = np.where(affinity.max(1)>=PARAMS['weak_iou'],2,
                                int(full[mask,1].max()>=PARAMS['score']))
    level = (short[donor]<16.).astype(int)+2*(rows[:,1]>=PARAMS['score']).astype(int)
    return Opportunities(donor,rows[:,0].astype(int)-1,eligible,3*level[:,None]+context)


def targets(det,pool,pseudo,novel,obs):
    """Use only missed teacher boxes, and at most one donor per target."""
    y = np.zeros_like(obs.eligible)
    if not len(pseudo) or not len(obs.donor):
        return y
    full = np.concatenate((det,pool))
    overlap = intersection(full[:,2:],pseudo[:,1:])
    same = full[:,None,0]==pseudo[None,:,0]
    missed = ~((overlap>=.5)&same).any(0)
    for j in np.flatnonzero(missed):
        c = int(np.searchsorted(novel,pseudo[j,0]))
        if c==len(novel) or novel[c]!=pseudo[j,0]:
            raise ValueError('unexpected training pseudo label')
        values = np.where(obs.eligible[:,c],overlap[obs.donor,j],0.)
        i = values.argmax()
        if values[i]>=.5:
            y[i,c] = True
    return y


def accumulate(exposure,hits,obs,target):
    if (target.shape!=obs.eligible.shape or np.any(target&~obs.eligible)
            or exposure.shape!=hits.shape or exposure.shape!=(71,obs.eligible.shape[1],N_BINS)):
        raise ValueError('wrong completion counts')
    i,j = np.nonzero(obs.eligible)
    coord = obs.category[i],j,obs.bins[i,j]
    np.add.at(exposure,coord,1)
    np.add.at(hits,coord,target[i,j])


@dataclass(frozen=True)
class Probabilities:
    transition: np.ndarray
    joint: np.ndarray
    donor_shuffle: np.ndarray


def fit(exposure,hits,seed=3407):
    if (exposure.ndim!=3 or exposure.shape[0]!=71 or hits.shape!=exposure.shape
            or not np.isfinite(hits).all() or not np.isfinite(exposure).all() or
            np.any(hits>exposure) or np.any(hits<0)):
        raise ValueError('inconsistent opportunities')
    a,b = exposure.sum(2),hits.sum(2)
    prior = (b.sum(0)+.5)/(a.sum(0)+1.)
    t = (b+PARAMS['prior']*prior)/(a+PARAMS['prior'])
    j = (hits+PARAMS['conditional']*t[:,:,None])/(exposure+PARAMS['conditional'])
    # A derangement of the row index leaves image, cues, target columns and
    # eligible boxes fixed. The true donor-to-target relationship is broken.
    order = np.random.default_rng(seed).permutation(len(t))
    shuffled = np.empty(len(order),int)
    shuffled[order] = np.roll(order,1)
    return Probabilities(t,j,shuffled)


def candidates(obs,model,mode):
    if mode=='transition':
        raw = model.transition[obs.category]
    elif mode in ('joint','shuffle','forced','forced_shuffle'):
        source = model.donor_shuffle[obs.category] if mode.endswith('shuffle') else obs.category
        raw = model.joint[source[:,None],np.arange(obs.eligible.shape[1])[None,:],obs.bins]
    else:
        raise ValueError('unsupported completion method')
    return np.where(obs.eligible,raw,-1.)


def replace(det,obs,model,novel,mode):
    """Spend at most one Novel slot. A negative control receives exactly the same score."""
    if mode not in MODES:
        raise ValueError('invalid completion arm')
    available = np.flatnonzero(np.isin(det[:,0],novel))
    if mode=='original' or not obs.eligible.any() or not len(available):
        return det.copy(),None
    index = int(available[np.argmin(det[available,1])])
    values = candidates(obs,model,mode)
    a,b = np.unravel_index(values.argmax(),values.shape)
    q = values[a,b] if not mode.endswith('shuffle') else candidates(obs,model,'joint').max()
    score = .01+.99*float(q)
    if not mode.startswith('forced') and score<=det[index,1]:
        return det.copy(),None
    out = det.astype(float,copy=True)
    donor = int(obs.donor[a])
    out[index,2:] = det[donor,2:]
    out[index,1] = score
    out[index,0] = novel[b]
    return out,dict(dropped=index,donor=donor,label=int(novel[b]),probability=float(q))


def load_model(path,expected):
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    if (sha256(raw).hexdigest()!=expected or doc['params']!=PARAMS or
            len(doc['novel'])!=18 or doc['novel']!=sorted(set(doc['novel'])) or
            doc['images']!=2865 or doc['positives']!=18604 or
            any(Path(k).name!=k or sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()!=h
                for k,h in doc['code'].items())):
        raise ValueError('inconsistent training estimates')
    exposure,hits = np.asarray(doc['exposure']),np.asarray(doc['hits'])
    if exposure.shape!=(71,18,N_BINS):
        raise ValueError('invalid transition dimensions')
    return doc['novel'],fit(exposure,hits)
