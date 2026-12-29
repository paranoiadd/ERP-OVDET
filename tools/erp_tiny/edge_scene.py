"""Predict scene-dependent corrections using only Base detections in the same panorama."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .edge_regression import SELF, TYPES, move
except ImportError:
    from edge_regression import SELF, TYPES, move


DOMAINS = ('360datasets','OSV','indoor','pandora')
RULES = ('original','pooled','direct','sphere','soft','soft_center','soft_small','soft_reverse',
         'known','excluded')
DIAGNOSTIC = ('known','excluded','soft_reverse')
PARAMS = dict(scene_ridge=4.,prior=128.,cue_floor=.1,dimension=71)


def context(rows, base):
    """A single per-category maximum. Excludes resolution, path, split and Novel predictions."""
    if (rows.ndim!=2 or rows.shape[1]!=6 or not np.isfinite(rows).all()
            or np.any((rows[:,1]<0.)|(rows[:,1]>1.)) or np.any(rows[:,0]!=rows[:,0].astype(int))
            or np.any((rows[:,0]<1.)|(rows[:,0]>PARAMS['dimension']))):
        raise ValueError('invalid context detector')
    if len(base)!=len(set(base)) or not set(base)<=set(range(1,72)):
        raise ValueError('invalid class index')
    peak = np.zeros(PARAMS['dimension'],float)
    np.maximum.at(peak,rows[:,0].astype(int)-1,rows[:,1])
    peak[peak<PARAMS['cue_floor']] = 0.
    return peak[np.array(base,int)-1]


def classification(features,coeff):
    """Use normalized multinomial evidence. Only a training label identifies each specialist."""
    if features.ndim!=2 or coeff.shape!=(features.shape[1]+1,len(DOMAINS)):
        raise ValueError('invalid classifier input')
    logits = features@coeff[1:]+coeff[:1]
    raw = np.exp(logits-logits.max(1,keepdims=True))
    return raw/raw.sum(1,keepdims=True)


def augmented(rows,w,h,x,cues,mode):
    """An independent correction without the domain labels. Include latitude only on 2:1 frames."""
    if mode not in ('sphere','direct'):
        raise ValueError(mode)
    basic = x[:,:len(SELF)]
    if mode=='direct':
        context_rows = np.broadcast_to(cues,(len(rows),len(cues))) if cues.ndim==1 else cues
        return np.column_stack((basic,context_rows))
    sphere = np.broadcast_to(np.asarray(w)==2*np.asarray(h),(len(rows),)).astype(float)
    angle = sphere*np.pi*(.5-(rows[:,3]+rows[:,5])/(2.*np.asarray(h)))
    return np.column_stack((basic,sphere,np.sin(angle),1.-np.cos(angle),
                            np.sin(angle)*basic[:,1],np.sin(angle)*basic[:,4]))


def adjust(rows,w,h,x,context_vector,model,mode,*,diagnostic_source=None):
    if mode not in RULES or (mode in ('known','excluded'))!=(diagnostic_source is not None):
        raise ValueError('source metadata permitted for diagnostic controls only')
    if mode=='original':
        return rows[:,2:].copy()
    basic = x[:,:len(SELF)]
    if mode=='pooled':
        delta = basic@np.asarray(model['pooled']).T
    elif mode in ('direct','sphere'):
        delta = augmented(rows,w,h,x,context_vector,mode)@np.asarray(model[mode]).T
    elif mode in ('known','excluded'):
        if diagnostic_source not in DOMAINS:
            raise ValueError('unknown training domain')
        delta = basic@np.asarray(model[mode][diagnostic_source]).T
    else:
        p = classification(context_vector[None,:],np.asarray(model['classifier']))[0]
        if mode=='soft_reverse':
            p = p[::-1]
        blended = sum(p[j]*np.asarray(model['known'][name]) for j,name in enumerate(DOMAINS))
        delta = basic@blended.T
        if mode=='soft_center':
            delta = np.tile(.5*(delta[:,:2]+delta[:,2:]),(1,2))
        if mode=='soft_small':
            delta *= basic[:,4:5]
    return move(rows,delta,w,h)


def load(path,expected):
    data = Path(path).read_bytes()
    m = json.loads(data)
    if (sha256(data).hexdigest()!=expected or m['params']!=PARAMS or m['domains']!=list(DOMAINS)
            or len(m['novel'])!=18 or set(m['base'])&set(m['novel']) or len(m['base'])!=50
            or set(m['models'])!=set(TYPES)
            or any(sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()!=v
                   for k,v in m['code'].items())):
        raise ValueError('different context table or code')
    return m
