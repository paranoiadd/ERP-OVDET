"""Separate geometric and score updates at high confidence without any validation-set threshold search."""
import numpy as np

try:
    from .scale_complement import combine, validate
except ImportError:
    from scale_complement import combine, validate


CASES = ('positions','protected','inverted')
BOUND = .5


def guard(head,repeat,joint,full,mode):
    """Select the original versus refined response without changing the decision to admit a new object."""
    if mode not in CASES or any(x.shape!=head.shape for x in (repeat,joint,full)) or (
            not np.array_equal(head[:,0],repeat[:,0]) or not np.array_equal(full[:,:2],joint[:,:2])):
        raise ValueError('inconsistent scale stages')
    stayed = (repeat==joint).all(axis=1)
    if not np.array_equal(head[stayed,2:],joint[stayed,2:]) or (
            (head[~stayed,1]>=BOUND).any() or (full[~stayed,1]>BOUND).any()
            or not np.array_equal(full[~stayed,2:],joint[~stayed,2:])):
        raise ValueError('wrong exchange or moved replacement')
    weight = np.clip(1.-head[stayed,1]/BOUND,0.,1.)
    if mode=='inverted':
        weight = 1.-weight
    out = full.copy()
    out[stayed,2:] = head[stayed,2:]+weight[:,None]*(full[stayed,2:]-head[stayed,2:])
    if mode!='positions':
        out[stayed,1] = head[stayed,1]+weight*(full[stayed,1]-head[stayed,1])
    if mode=='protected':
        high = head[:,1]>=BOUND
        if not np.array_equal(out[high],head[high]) or (out[~high,1]>BOUND).any():
            raise ValueError('strong slots or cutoff changed')
    return out


def guarded_scale(head,other,w,h,mode='protected',frame=0):
    repeat,_ = combine(head,other,w,h,'repeat',frame)
    joint,_ = combine(head,other,w,h,'joint',frame)
    full,stats = combine(head,other,w,h,'boxes',frame)
    out = guard(head,repeat,joint,full,mode)
    validate(out,w,h)
    return out,stats
