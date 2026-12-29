"""Teacher-first agreement and context ablations. No validation statistics or learned cutoffs."""
from dataclasses import dataclass

import numpy as np

try:
    from .cross_model import SETTINGS, mix
    from .fusion import nms
except ImportError:
    from cross_model import SETTINGS, mix
    from fusion import nms


@dataclass(frozen=True)
class Policy:
    source: str
    prior: str = ''
    guard: bool = False
    views: bool = False
    self_context: bool = False


POLICIES = {
    'teacher': Policy('teacher'),
    'teacher_self': Policy('teacher','sector',self_context=True),
    'teacher_scene': Policy('teacher','sector'),
    'anchor': Policy('anchor'),
    'global': Policy('anchor','global'),
    'shuffle': Policy('anchor','shuffle'),
    'sector': Policy('anchor','sector'),
    'guard': Policy('anchor',guard=True),
    'protected': Policy('anchor','sector',guard=True),
    'scaled': Policy('novel_scale','sector',guard=True),
    'vote': Policy('anchor',views=True),
    'vote_sector': Policy('anchor','sector',views=True),
    'vote_guard': Policy('anchor','sector',guard=True,views=True),
    'vote_scaled': Policy('novel_scale','sector',guard=True,views=True),
}


def view_votes(detections,observations):
    """An ERP and a crop count as two views. Left and right alone share a scale."""
    flags = {}
    for obs in observations:
        x,y,w,h = obs['bbox']
        if min(w,h)<=0:
            continue
        key = (obs['category_id'],obs['score'],x,y,x+w,y+h)
        views = set(obs['views'])
        if (not views or len(views)!=len(obs['views']) or not views<={'erp','left','right'}
                or key in flags):
            raise ValueError('ambiguous view history')
        flags[key] = 'erp' in views and len(views)>1
    if any(tuple(r) not in flags for r in detections):
        raise ValueError('cannot reproduce teacher views')
    return np.asarray([flags[tuple(r)] for r in detections],bool)


def corroborate(teacher,votes):
    """Give 1.5x odds to cross-scale repeats without moving any box."""
    if votes.shape!=(len(teacher),) or votes.dtype!=bool:
        raise ValueError('teacher view alignment')
    out = teacher.astype(float,copy=True)
    q = out[votes,1]
    out[votes,1] = 1.5*q/(1.+.5*q)
    return out


def combine(student,teacher,native,width,height,name,tables,evidence,votes):
    policy = POLICIES[name]
    novel = tables['sector'].novel
    right = corroborate(teacher,votes) if policy.views else teacher
    if policy.source=='teacher':
        result = right.copy()
    elif policy.source=='anchor' and policy.guard:
        base = student[~np.isin(student[:,0],novel)]
        if len(student)>100:
            raise ValueError('student outside the output budget')
        i,j = evidence[0]
        a,b = student.astype(float,copy=True),right.astype(float,copy=True)
        # Same scoring and class-wise NMS as the anchor baseline, but all Base
        # detections have reserved slots. Truncation occurs after reserving them.
        b[j,1] += .35*(1.-b[j,1])*a[i,1]
        a[:,1] = .01+.09*a[:,1]
        pool = np.concatenate((a,b))
        result = np.concatenate((base,nms(pool[np.isin(pool[:,0],novel)],max_count=100-len(base))))
    else:
        # Only pair indices, never a fitted confidence, enter these baselines.
        result = mix(student,right,width,height,SETTINGS[policy.source],novel,evidence)
    if policy.prior:
        cues = teacher if policy.self_context else native
        result = tables[policy.prior].adjust(result,cues,width,height)
    if len(result)>100:
        raise ValueError('over output budget')
    if policy.guard and not np.array_equal(result[~np.isin(result[:,0],novel)],
                                             student[~np.isin(student[:,0],novel)]):
        raise ValueError('changed protected detections')
    return result
