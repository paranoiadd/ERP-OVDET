"""Vary only the recovery of a retained student score; teacher evidence and new detections stay fixed."""
import numpy as np

try:
    from .teacher_resolution import combine, fraction, restore
except ImportError:
    from teacher_resolution import combine, fraction, restore


MODES = ('anchor','soft','confident','opposite')
CUTOFF = .5


def variants(head,student,teacher,source,w,h):
    original,stats = combine(head,student,teacher,source,w,h,'agree')
    tiny = fraction(head,w,h,'tiny')
    tiny[teacher] = 0.
    expected = restore(head[:,1],source,tiny)
    # The underlying policy only boosts existing teacher slots after replacing student slots.
    # Check that every displaced student has been identified before using its old confidence.
    retained = (~teacher)&(expected==original[:,1])
    if int((~teacher&~retained).sum())!=stats['replaced']:
        raise ValueError('ambiguous retained slot')
    promote = retained&(expected>head[:,1])
    high = source>=CUTOFF
    controls = {'anchor':np.zeros(len(head)), 'soft':source,
                'confident':high.astype(float), 'opposite':(~high).astype(float)}
    bank = {'agree':original}
    for name,gate in controls.items():
        new = original.copy()
        new[retained,1] = restore(head[:,1],source,tiny*gate)[retained]
        if not (np.array_equal(new[~retained],original[~retained]) and
                np.all((head[retained,1]<=new[retained,1])&(new[retained,1]<=original[retained,1]))):
            raise ValueError('unexpected recovery')
        bank[name] = new
    return bank,dict(stats,retained=int(retained.sum()),strong=int((promote&high).sum()),
                     weak=int((promote&~high).sum()))


def recover_selectively(head,student,teacher,source,w,h,mode='confident'):
    if mode not in MODES and mode!='agree':
        raise ValueError('unknown recovery')
    outputs,stats = variants(head,student,teacher,source,w,h)
    return outputs[mode],stats
