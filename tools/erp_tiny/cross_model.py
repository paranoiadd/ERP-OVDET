"""Optional inference with two detectors. Never needed by the student-only path."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .consensus import pairs
    from .fusion import intersection, nms
    from .geometry import canonical_short
except ImportError:
    from consensus import pairs
    from fusion import intersection, nms
    from geometry import canonical_short


COLUMNS = ('bias','logit','score','log_short','short_sq','elongation','small','logit_small',
           'repeat','iou','confirmation','rival','repeat_small','repeat_score',
           'full','latitude','ratio_gap','center_gap')
DEPTH = dict(score=3,size=8,cross=14,full=18)
VIEWS = ('student','teacher')
TRAIN_TEACHER = '714c4448d3fc994f06e4abf15ef249722fe5e5ad728d6d61b70eb4c277ab9ce5'
EVAL_TEACHER = 'd07c754448ee75ca0284f0ec0a26dcc8d14b3663bdbcba1d74f9fcfb87599327'


@dataclass(frozen=True)
class Setting:
    score: str
    boxes: bool = False
    novel_only: bool = False
    context: bool = False


SETTINGS = {
    'union': Setting('raw'),
    'support': Setting('support'),
    'anchor': Setting('anchor'),
    'scale': Setting('scale'),
    'scale_box': Setting('scale',True),
    'novel_scale': Setting('scale',False,True),
    'novel_box': Setting('scale',True,True),
    'base_score': Setting('score'),
    'base_size': Setting('size'),
    'base_cross': Setting('cross'),
    'base_full': Setting('full'),
    'base_box': Setting('full',True),
    'base_novel': Setting('full',True,True),
    'novel_context': Setting('scale',True,True,True),
    'base_context': Setting('full',True,True,True),
}


def size_gate(boxes,w,h):
    # A native short side <=16 px gives full weight to the detail path.
    return np.clip((48.-canonical_short(boxes,w,h))/32.,0.,1.)


def features(rows,other,w,h):
    if (min(w,h)<=0 or any(x.ndim!=2 or x.shape[1]!=6 or np.any(x[:,4:]<=x[:,2:4])
            or np.any((x[:,1]<0)|(x[:,1]>1)) or not np.isfinite(x).all() for x in (rows,other))):
        raise ValueError('invalid paired detections')
    n = len(rows)
    if not n:
        return np.empty((0,len(COLUMNS)))
    span = rows[:,4:]-rows[:,2:4]
    p = rows[:,1].clip(1.e-5,1.-1.e-5)
    logit = np.log(p/(1.-p))
    z = np.log2(canonical_short(rows[:,2:],w,h)/32.).clip(-5.,5.)
    small = size_gate(rows[:,2:],w,h)
    ratio = np.log2(span[:,0]/span[:,1]).clip(-5.,5.)
    rep,iou,sup,rival,shape,gap = np.zeros((6,n))
    if len(other):
        overlap = intersection(rows[:,2:],other[:,2:])
        diff = rows[:,None,0]!=other[None,:,0]
        rival = ((overlap>=.5)*diff*other[None,:,1]).max(1)
        i,j = pairs(rows,other)
        if len(i):
            rep[i] = 1.
            iou[i] = overlap[i,j]
            sup[i] = other[j,1]
            span2 = other[j,4:]-other[j,2:4]
            shape[i] = np.abs(np.log2(span2[:,0]/span2[:,1])-ratio[i])
            gap[i] = np.abs((rows[i,2:4]+rows[i,4:]-other[j,2:4]-other[j,4:])/(2.*span[i])).sum(1)
    full = np.full(n,float(w==2*h))
    lat = full*(1.-np.cos(np.pi*((rows[:,3]+rows[:,5])/(2.*h)-.5)))
    return np.column_stack((np.ones(n),logit,p,z,z*z,np.abs(ratio),small,logit*small,
                            rep,iou,sup,rival,rep*small,rep*logit,full,lat,shape,gap))


def load_model(path,expected=None):
    raw = Path(path).read_bytes()
    sha = sha256(raw).hexdigest()
    rec = json.loads(raw)
    if ((expected and sha!=expected) or tuple(rec['columns'])!=COLUMNS or rec['depth']!=DEPTH
            or rec['teacher_sha256']!=TRAIN_TEACHER or rec['train_images']!=2865
            or len(rec['excluded'])!=18 or set(rec['fits'])!=set(VIEWS)):
        raise ValueError('wrong paired model')
    table = {}
    for tag in VIEWS:
        table[tag] = {}
        for key,stop in DEPTH.items():
            a = np.asarray(rec['fits'][tag][key],float)
            if a.shape!=(len(COLUMNS),) or not np.isfinite(a).all() or np.any(a[stop:]):
                raise ValueError('bad detector coefficient')
            table[tag][key] = a
    return table,sha


def prepare(student,teacher,w,h,models):
    """Share deterministic evidence across ablations for the same two inputs."""
    scores = {}
    for tag,a,b in (('student',student,teacher),('teacher',teacher,student)):
        x = features(a,b,w,h)
        scores[tag] = {k:1./(1.+np.exp(-(x@v).clip(-40.,40.))) for k,v in models[tag].items()}
    return pairs(student,teacher),scores


def mix(student,teacher,w,h,setting,novel,evidence):
    """One reciprocal pair can move just one detection on each side."""
    if setting not in SETTINGS.values():
        raise ValueError('unknown paired policy')
    a,b = student.astype(float,copy=True),teacher.astype(float,copy=True)
    if setting.score=='raw':
        return nms(np.concatenate((a,b)))
    (i,j),scores = evidence
    p,q = a[i,1].copy(),b[j,1].copy()
    if setting.score in DEPTH:
        for tag,x in zip(VIEWS,(a,b)):
            # Keep the admitted detector candidates even at low predicted quality.
            x[:,1] = .01+.99*scores[tag][setting.score]
    elif setting.score=='support':
        a[i,1] += .35*(1.-p)*q*(p>=q)
        b[j,1] += .35*(1.-q)*p*(q>p)
    elif setting.score in ('anchor','scale'):
        # Preserve the teacher score floor as the crossover for large unmatched objects.
        ceiling = .10 + (.40*size_gate(a[:,2:],w,h) if setting.score=='scale' else 0.)
        a[:,1] = .01+(ceiling-.01)*a[:,1]
        b[j,1] = q+.35*(1.-q)*p
    else:
        raise ValueError('invalid scoring rule')
    if setting.boxes and len(i):
        # Teacher gets 1/4 of the coordinate vote at a <=16 px short side and
        # 3/4 at >=48 px. The midpoint controls size independently of score.
        average = .5*(a[i,2:]+b[j,2:])
        alpha = .75-.5*size_gate(average,w,h)
        shared = (1.-alpha[:,None])*a[i,2:]+alpha[:,None]*b[j,2:]
        a[i,2:] = shared
        b[j,2:] = shared
    if setting.novel_only:
        novel = tuple(novel)
        base = student[~np.isin(student[:,0],novel)]
        use = np.concatenate((a[np.isin(a[:,0],novel)],b[np.isin(b[:,0],novel)]))
        if len(base)>100:
            raise ValueError('invalid student budget')
        # Preserve every Base output and its order. Novel uses only the remaining slots.
        free = 100-len(base)
        selected = nms(use,max_count=free) if free else use[:0]
        return np.concatenate((base,selected))
    return nms(np.concatenate((a,b)))
