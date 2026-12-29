"""Restore a student's evidence where the external teacher has little angular support."""
from dataclasses import dataclass

import numpy as np

try:
    from .scale_complement import match, validate
except ImportError:
    from scale_complement import match, validate


@dataclass(frozen=True)
class Policy:
    gate: str = ''
    candidates: bool = False
    coordinate: bool = False
    agreement: bool = False


POLICY = dict(identity=Policy(),all=Policy('all'),opposite=Policy('opposite'),
              tiny=Policy('tiny'),swap=Policy(candidates=True),joint=Policy('tiny',True),
              boxes=Policy('tiny',True,True),agree=Policy('tiny',True,True,True))
PARAMS = dict(native=[1333,800],tiny=8.,stop=32.,max_interpolation=.5,
              student_floor=.01,student_scale=.09,max_move=.5)


def fraction(rows,w,h,gate):
    if gate in ('','all'):
        return np.full(len(rows),float(gate=='all'))
    if gate not in ('tiny','opposite'):
        raise ValueError('unrecognized resolution rule')
    native = min(PARAMS['native'][0]/w,PARAMS['native'][1]/h)
    short = native*np.min(rows[:,4:]-rows[:,2:4],axis=1)
    u = np.clip((PARAMS['stop']-short)/(PARAMS['stop']-PARAMS['tiny']),0.,1.)
    return u if gate=='tiny' else 1.-u


def restore(score,ref,fraction):
    """Geometric interpolation. A confidence already boosted above the student is left intact."""
    target = np.maximum(score,ref)
    alpha = PARAMS['max_interpolation']*fraction
    valid = (score>0)&(target>score)&(alpha>0)
    out = score.copy()
    out[valid] *= np.power(target[valid]/score[valid],alpha[valid])
    return out


def combine(head,student,teacher,source,w,h,mode):
    policy = POLICY[mode]
    validate(head,w,h)
    validate(student,w,h)
    if (teacher.shape!=(len(head),) or teacher.dtype!=bool or source.shape!=teacher.shape or
        not np.isfinite(source).all() or (source<0.).any() or (source>1.).any() or len(head)>100):
        raise ValueError('inconsistent roles or raw scores')
    out = head.astype(float,copy=True)
    stats = dict(restored=0,supported=0,replaced=0,changed_boxes=0)
    if not len(head) or mode=='identity':
        return out,stats
    if policy.gate:
        weight = fraction(head,w,h,policy.gate)
        weight[teacher] = 0.
        out[:,1] = restore(out[:,1],source,weight)
        stats['restored'] = int((out[:,1]!=head[:,1]).sum())
    if not policy.candidates or not len(student):
        return out,stats
    mate,agreement,unique = match(head,student,w,h)
    matched = mate>=0
    stats['supported'] = int((matched&teacher).sum())
    alt = student[mate[matched]]
    size = fraction(head[matched],w,h,'tiny')
    trust = size*agreement[matched]*np.sqrt(alt[:,1])
    if policy.coordinate:
        # Reconcile coordinates using a bounded convex combination, with the same class.
        alpha = np.minimum(PARAMS['max_move'],trust)
        out[matched,2:] += alpha[:,None]*(alt[:,2:]-out[matched,2:])
        stats['changed_boxes'] = int((out[:,2:]!=head[:,2:]).any(1).sum())
    if policy.agreement:
        # Only another detector can verify the teacher. Never count a student twice.
        out[matched,1] = restore(out[matched,1],alt[:,1],trust*teacher[matched])
    allowed = np.flatnonzero(~teacher)
    if len(allowed):
        new = student[unique].astype(float,copy=True)
        contribution = fraction(new,w,h,'tiny')
        proxy = PARAMS['student_floor']+PARAMS['student_scale']*new[:,1]
        new[:,1] = contribution*restore(proxy,new[:,1],contribution)
        new = new[new[:,1]>.01]
        pool = np.concatenate((out[allowed],new))
        top = np.argsort(-pool[:,1],kind='stable')[:len(allowed)]
        rejected = allowed[~np.isin(np.arange(len(allowed)),top)]
        replacements = top[top>=len(allowed)]
        out[rejected] = pool[replacements]
        stats['replaced'] = len(rejected)
    validate(out,w,h)
    return out,stats
