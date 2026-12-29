"""Three frozen student predictions. Each detector may support a given box at most once."""
import numpy as np

try:
    from .scale_complement import match, validate
except ImportError:
    from scale_complement import match, validate


CASES = ('scores','positions','both','proposals')
PARAMS = dict(missing_score=0.,members=3,geometry='score_times_overlap',cap='existing_novel_slots')


def support(head,peer,w,h):
    mates,quality,unused = match(head,peer,w,h)
    active = mates>=0
    expected = np.zeros(len(head))
    other = np.zeros((len(head),4))
    other[active] = peer[mates[active],2:]
    expected[active] = peer[mates[active],1]
    return expected,quality,other,peer[unused]


def new_pairs(first,second,w,h):
    index,_,_ = match(first,second,w,h)
    agree = index>=0
    left,right = first[agree],second[index[agree]]
    weight = left[:,1]+right[:,1]
    keep = weight>0.
    new = left[keep].astype(float,copy=True)
    new[:,1] = weight[keep]/3.
    new[:,2:] += (right[keep,2:]-new[:,2:])*(right[keep,1]/weight[keep])[:,None]
    return new


def evaluate(head,first,second,w,h):
    for batch in (head,first,second):
        validate(batch,w,h)
        if len(batch)>100:
            raise ValueError('too many proposals')
    a,qa,xa,ua = support(head,first,w,h)
    b,qb,xb,ub = support(head,second,w,h)
    # Missing agreement is zero evidence. The unmodified reference retains its own support.
    scores = head.astype(float,copy=True)
    scores[:,1] += ((a-head[:,1])+(b-head[:,1]))/3.
    weight = head[:,1]+a*qa+b*qb
    step = (xa-head[:,2:])*(a*qa)[:,None]+(xb-head[:,2:])*(b*qb)[:,None]
    positions = head.astype(float,copy=True)
    positions[:,2:] += np.divide(step,weight[:,None],out=np.zeros_like(step),where=weight[:,None]>0.)
    both = positions.copy()
    both[:,1] = scores[:,1]
    # Only two mutually corroborating peers may introduce a new hypothesis. No Base slot is available.
    pool = np.concatenate((both,new_pairs(ua,ub,w,h)))
    selected = np.argsort(-pool[:,1],kind='stable')[:len(head)]
    entering = selected[selected>=len(head)]
    free = np.flatnonzero(~np.isin(np.arange(len(head)),selected))
    proposals = both.copy()
    proposals[free] = pool[entering]
    out = dict(scores=scores,positions=positions,both=both,proposals=proposals)
    for value in out.values():
        validate(value,w,h)
    return out,dict(supported=int(((qa>0)|(qb>0)).sum()),unanimous=int(((qa>0)&(qb>0)).sum()),
                    replaced=len(free),agreeing_new=len(pool)-len(head))
