"""Calibrate geometry on manual Base examples. Inputs use one-based xyxy detections."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .consensus import pairs
    from .geometry import canonical_short
except ImportError:
    from consensus import pairs
    from geometry import canonical_short


SELF = ('constant','log_span','shape','raw_score','small','score_size','left','top','right','bottom')
MATCH = ('both','other_score','overlap','small_both','size_both','width_ratio','height_ratio')
PLACES = ('erp','sin_latitude','compression','vertical_scale')
SLOPES = ('shift','shift_score','shift_other','shift_size','shift_overlap','shift_small')
BASIS = ('self','paired','sphere')
PARAMS = dict(limit=.125, transition=.04, ridge=16., passes=8, min_iou=.50, gain=.5)
TYPES = ('student','teacher')


def aligned_iou(a,b):
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=4:
        raise ValueError('expected aligned xyxy')
    overlap = np.maximum(np.minimum(a[:,2:],b[:,2:])-np.maximum(a[:,:2],b[:,:2]),0.).prod(1)
    return overlap/((a[:,2:]-a[:,:2]).prod(1)+(b[:,2:]-b[:,:2]).prod(1)-overlap)


def span(rows):
    return np.tile(rows[:,4:]-rows[:,2:4],(1,2))


def design(rows,other,w,h):
    """Gate normalized partner edge differences with score and scale. No class-specific weights."""
    if (w<=0 or h<=0 or any(v.ndim!=2 or v.shape[1]!=6 or not np.isfinite(v).all()
            or (v[:,4:]<=v[:,2:4]).any() or ((v[:,1]<0)|(v[:,1]>1)).any() for v in (rows,other))):
        raise ValueError('invalid training or inference view')
    n = len(rows)
    coords = rows[:,2:]
    extent = span(rows)
    short = canonical_short(coords,w,h)
    z = np.log2(short/32.).clip(-5.,5.)
    shape = np.log2(extent[:,0]/extent[:,1]).clip(-5.,5.)
    small = np.clip((48.-short)/32.,0.,1.)
    p = rows[:,1]
    border = np.column_stack((coords[:,:2],np.array([w,h])-coords[:,2:]))
    boundary = np.clip(1.-border/extent,0.,1.)
    plain = np.column_stack((np.ones(n),z,shape,p,small,z*p,boundary))
    i,j = pairs(rows,other)
    repeated,confidence,overlap = np.zeros((3,n))
    shift = np.zeros((n,4))
    ratio = np.zeros((n,2))
    repeated[i] = 1.
    if len(i):
        a,b = coords[i],other[j,2:]
        confidence[i] = other[j,1]
        overlap[i] = aligned_iou(a,b)
        ratio[i] = np.log((b[:,2:]-b[:,:2])/extent[i,:2])
        shift[i] = (b-a)/extent[i]
    partner = np.column_stack((repeated,confidence,overlap,repeated*small,repeated*z,ratio))
    sphere = np.full(n,float(w==2*h))
    angle = sphere*np.pi*(.5-(coords[:,1]+coords[:,3])/(2.*h))
    pos = np.column_stack((sphere,np.sin(angle),1.-np.cos(angle),z*np.sin(angle)))
    gates = np.column_stack((np.ones(n),p,confidence,z,overlap,small))
    deltas = shift[:,:,None]*gates[:,None,:]
    return np.column_stack((plain,partner,pos)),deltas


def features(x,d,mode,axis=None):
    if (mode not in BASIS or x.shape!=(len(x),len(SELF)+len(MATCH)+len(PLACES))
            or d.shape!=(len(x),4,len(SLOPES))):
        raise ValueError('malformed regression features')
    if mode=='self':
        return x[:,:len(SELF)]
    control = x if mode=='sphere' else x[:,:len(SELF)+len(MATCH)]
    # A scalar localization quality estimate receives unsigned edge disagreement.
    return np.column_stack((control,np.abs(d[:,:,0]) if axis is None else d[:,axis]))


def move(boxes, steps, w, h):
    if (steps.shape!=(len(boxes),4) or not np.isfinite(steps).all()
            or np.any(w<=0) or np.any(h<=0)):
        raise ValueError('invalid predicted shifts')
    result = boxes[:,2:]+np.clip(steps,-PARAMS['limit'],PARAMS['limit'])*span(boxes)
    bounds = np.broadcast_to(np.stack(np.broadcast_arrays(w,h),axis=-1), (len(boxes),2))
    result = np.minimum(np.maximum(result,0.),np.tile(bounds,(1,2)))
    if np.any(result[:,2:]<=result[:,:2]):
        raise ValueError('empty corrected boxes')
    return result


def correction(x,d,mode,params):
    coef = np.asarray(params['edges'],float)
    steps = np.column_stack([np.sum(features(x,d,mode,k)*coef[k],axis=1) for k in range(4)])
    prob = features(x,d,mode) @ np.asarray(params['quality'],float)
    expected = prob.clip(.1,1.)
    ratio = np.log(expected/params['mean_quality'])
    return steps,ratio


def apply(boxes,steps,ratio,w,h,refine,rerank,small=False):
    """Keep class and row order. Score-only and geometry-only interventions are separate."""
    if (steps.shape!=(len(boxes),4) or ratio.shape!=(len(boxes),)
            or not np.isfinite(steps).all() or not np.isfinite(ratio).all()):
        raise ValueError('invalid proposal corrections')
    out = boxes.astype(float,copy=True)
    weight = np.ones(len(boxes))
    if small:
        weight = np.clip((48.-canonical_short(boxes[:,2:],w,h))/32.,0.,1.)
    if refine:
        out[:,2:] = move(boxes,weight[:,None]*steps,w,h)
    if rerank:
        odds = np.exp(np.clip(PARAMS['gain']*ratio*weight,-np.log(2.),np.log(2.)))
        p = boxes[:,1]
        out[:,1] = p*odds/(1.-p+p*odds)
    return out


def load_model(path,expected):
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if (sha256(raw).hexdigest()!=expected or cfg['params']!=PARAMS or cfg['used']!=2731
            or len(cfg['novel'])!=18 or any(sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()!=v
                                          for k,v in cfg['code'].items())):
        raise ValueError('changed edge calibration model or code')
    x = np.zeros((1,len(SELF)+len(MATCH)+len(PLACES)))
    d = np.zeros((1,4,len(SLOPES)))
    for k in TYPES:
        for name in BASIS:
            steps,ratio = correction(x,d,name,cfg['models'][k][name])
            if not np.isfinite(steps).all() or not np.isfinite(ratio).all():
                raise ValueError('nonfinite coefficients')
    return cfg
