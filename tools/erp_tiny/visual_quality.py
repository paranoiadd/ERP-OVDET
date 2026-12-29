"""Rank current detections using a frozen projected visual crop. No change to box geometry."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit


CONTROL = ('bias','logit','score','size','size_squared','shape','small','small_logit',
           'latitude','sphere')
EXTRA = ('cosine','relative','margin','gap','entropy','small_margin','small_gap','logit_margin')
TARGETS = ('match50','match')
BANKS = ('base','novel')
PARAMS = dict(ridge=4.,appearance_ridge=8.,gain=.5,limit=float(np.log(2.)))


def features(c,score,boxes,w,h,visual,text):
    n = len(c)
    if (c.shape!=(n,) or c.dtype.kind not in 'iu' or np.any((c<1)|(c>71)) or
            score.shape!=(n,) or np.any((score<0)|(score>1)) or boxes.shape!=(n,4) or
            w.shape!=(n,) or h.shape!=(n,) or np.any((w<=0)|(h<=0)) or
            np.any(boxes[:,2:]<=boxes[:,:2]) or
            visual.shape!=(n,512) or text.shape!=(71,512) or
            not np.allclose(np.linalg.norm(visual,axis=1),1.,atol=2e-6) or
            not np.allclose(np.linalg.norm(text,axis=1),1.,atol=2e-6)):
        raise ValueError('incorrect verification examples')
    f = np.minimum(1333./w,800./h)
    sx = np.floor(f*w+.5)/w
    sy = np.floor(f*h+.5)/h
    span = boxes[:,2:]-boxes[:,:2]
    short = np.minimum(span[:,0]*sx,span[:,1]*sy)
    size = np.log2(short/32.).clip(-6.,6.)
    shape = np.abs(np.log2(span[:,0]/span[:,1])).clip(0.,6.)
    z = logit(score.clip(.00001,.99999))
    small = np.clip((48.-short)/32.,0.,1.)
    sphere = (w==2*h).astype(float)
    latitude = sphere*(1.-np.cos(np.pi*((boxes[:,1]+boxes[:,3])/(2.*h)-.5)))
    similarity = visual.astype(float)@text.astype(float).T*100.
    own = similarity[np.arange(n),c-1].copy()
    relative = own-similarity.mean(1)
    maximum = similarity.max(1)
    prob = np.exp(similarity-maximum[:,None])
    normal = prob.sum(1)
    prob /= normal[:,None]
    entropy = -(prob*np.log(prob.clip(1e-100,None))).sum(1)
    margin = own-maximum-np.log(normal/71.)
    similarity[np.arange(n),c-1] = -np.inf
    gap = own-similarity.max(1)
    a = np.column_stack((np.ones(n),z,score,size,size*size,shape,small,z*small,latitude,sphere,
                         own,relative,margin,gap,entropy,margin*small,gap*small,z*margin))
    if not np.isfinite(a).all():
        raise ValueError('nonfinite verification feature')
    return a


def revise(raw,delta):
    if (raw.ndim!=1 or delta.shape!=raw.shape or np.any((raw<0)|(raw>1)) or
            not np.isfinite(raw).all() or not np.isfinite(delta).all()):
        raise ValueError('invalid residual')
    factor = np.exp(np.clip(PARAMS['gain']*delta,-PARAMS['limit'],PARAMS['limit']))
    return raw*factor/(1.-raw+raw*factor)


def appearance(classes,visual,channels):
    extra = np.zeros(len(classes))
    for k in np.unique(classes):
        subset = classes==k
        coeff = np.asarray(channels[str(k)],float)
        if coeff.shape!=(513,) or not np.isfinite(coeff).all():
            raise ValueError('invalid appearance weight')
        extra[subset] = visual[subset]@coeff[1:]+coeff[0]
    return extra


def correction(features,visual,classes,model,kind):
    if kind not in ('text','channels','joint'):
        raise ValueError('unknown verification model')
    delta = np.zeros(len(classes))
    if kind in ('text','joint'):
        delta = features@(np.asarray(model['full'])-np.asarray(model['control']))
    if kind in ('channels','joint'):
        delta += appearance(classes,visual,model['channels'])
    return delta


def load_model(path,expected,text_hash):
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if (sha256(raw).hexdigest()!=expected or cfg['params']!=PARAMS or cfg['text']!=text_hash or
            cfg['columns']!=list(CONTROL+EXTRA) or len(cfg['novel'])!=18 or
            cfg['counts']!={'base':24967,'novel':60201} or
            any(sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()!=v
                for k,v in cfg['code'].items())):
        raise ValueError('unexpected visual calibration data')
    for k in BANKS:
        for target in TARGETS:
            m = cfg['models'][k+'_'+target]
            a,b = np.asarray(m['control']),np.asarray(m['full'])
            if (a.shape!=(len(CONTROL+EXTRA),) or a.shape!=b.shape or np.any(a[len(CONTROL):]) or
                    not np.isfinite(a).all() or not np.isfinite(b).all() or
                    (set(map(int,m['channels']))!=set(cfg['novel']) if k=='novel' else 'channels' in m)):
                raise ValueError('unexpected model coefficients')
    return cfg
