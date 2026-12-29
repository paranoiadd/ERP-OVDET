"""A bounded, post-detection correction for category-specific aspect ratio and elevation."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .geometry import canonical_short
    from .sector_prior import odds, LIMIT, STRENGTH
except ImportError:
    from geometry import canonical_short
    from sector_prior import odds, LIMIT, STRENGTH


# The first six controls are present in both fits. Only the difference is transferred.
COLUMNS = ('bias','logit','log_short','short_sq','score_size','erp',
           'aspect','aspect_sq','vertical','vertical_sq','aspect_vertical')
COMMON = 6
GROUPS = {
    'aspect': (6,7),
    'elevation': (8,9),
    'joint': (6,7,8,9,10),
    'angular': (6,7,8,9,10),
    'shuffle': (6,7,8,9,10),
    'pooled': (6,7,8,9,10),
    'base': (6,7,8,9,10),
}
# No longitude or dataset identifier enters the predictor.
PARAMS = dict(columns=list(COLUMNS),groups={k:list(v) for k,v in GROUPS.items()},
              coefficient=STRENGTH,limit=float(LIMIT),regularization=8.,version=1)


def features(rows,w,h,angular=False):
    if (rows.ndim!=2 or rows.shape[1]!=6 or min(w,h)<=0 or not np.isfinite(rows).all() or
            np.any(rows[:,4:]<=rows[:,2:4]) or np.any((rows[:,1]<0)|(rows[:,1]>1))):
        raise ValueError('invalid detector rows')
    p = rows[:,1].astype(float).clip(1.e-5,1.-1.e-5)
    logit = np.log(p/(1.-p)).clip(-6.,6.)/2.
    span = rows[:,4:].astype(float)-rows[:,2:4]
    xy = rows[:,2:].astype(float)
    z = np.log2(canonical_short(xy,w,h)/32.).clip(-4.,4.)/2.
    full = w==2*h
    position = ((xy[:,1]+xy[:,3])/h-1.).clip(-1.,1.)
    ratio = span[:,0]/span[:,1]
    if angular and full:
        ratio *= np.cos(np.pi*position/2.).clip(.1,1.)
    r = np.log2(ratio).clip(-3.,3.)
    v = 3.*position
    return np.column_stack((np.ones(len(rows)),logit,z,z*z,logit*z,np.full(len(rows),float(full)),
                            r,r*r,v,v*v,r*v))


@dataclass(frozen=True)
class ShapePrior:
    mode: str
    novel: np.ndarray
    coef: np.ndarray

    def adjust(self,rows,w,h):
        if (rows.ndim!=2 or rows.shape[1]!=6 or np.any(rows[:,0]!=np.floor(rows[:,0]))
                or np.any((rows[:,0]<1)|(rows[:,0]>71))):
            raise ValueError('one-based detections required')
        out = rows.astype(float,copy=True)
        use = np.flatnonzero(np.isin(rows[:,0],self.novel))
        if len(use):
            labels = np.searchsorted(self.novel,rows[use,0].astype(int))
            x = features(out[use],w,h,self.mode=='angular')
            correction = np.sum(x*self.coef[labels],axis=1)
            out[use,1] = odds(out[use,1],correction)
        return out


def load_shape(path,mode,expected=None):
    raw = Path(path).read_bytes()
    sha = sha256(raw).hexdigest()
    doc = json.loads(raw)
    if (mode not in GROUPS or (expected and sha!=expected) or doc['params']!=PARAMS or
            set(doc['models'])!=set(GROUPS) or doc['teacher'] not in ('teacher','micro')):
        raise ValueError('wrong shape prior')
    novel = np.asarray(doc['novel'],int)
    coef = np.asarray(doc['models'][mode]['residual'],float)
    if (novel.shape!=(18,) or novel[0]<1 or novel[-1]>71 or np.any(np.diff(novel)<=0)
            or coef.shape!=(len(novel),len(COLUMNS)) or not np.isfinite(coef).all()):
        raise ValueError('wrong category or feature table')
    absent = sorted(set(range(COMMON,len(COLUMNS)))-set(GROUPS[mode]))
    if np.any(coef[:,absent]) or (mode in ('base','pooled') and np.any(coef!=coef[:1])):
        raise ValueError('incorrect ablation coefficients')
    return ShapePrior(mode,novel,coef),sha
