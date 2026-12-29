"""Select teacher or same-detector offsets by the geometry of training annotations."""
import numpy as np


RULES = ('own','teacher','projected','planar','center','size')
PROJECTED = ('indoor','pandora')


def parameters(model,role,mode,rule):
    """Return [n_domains, n_features, 4] before scene probability mixing.

    No class, domain label of an evaluation image or validation GT is an input.
    Projected experts use the BFoV/RBFoV convention from the training metadata.
    """
    names = model['domains']
    if (rule not in RULES or role not in ('student','teacher') or
            set(names)!={'indoor','pandora','OSV','360datasets'} or len(names)!=4):
        raise ValueError('unavailable calibration rule')
    own = np.asarray(model['models'][role][mode],float)
    teacher = np.asarray(model['models']['teacher'][mode],float)
    if own.ndim!=3 or own.shape!=teacher.shape or own.shape[0]!=len(names) or own.shape[2]!=4:
        raise ValueError('expected four center and extent offsets per expert')
    if rule in ('teacher','own'):
        return teacher if rule=='teacher' else own
    mask = np.array([k in PROJECTED for k in names])
    if rule=='planar':
        mask = ~mask
    mix = np.ones(4,bool)
    if rule=='center':
        mix[2:] = False
    if rule=='size':
        mix[:2] = False
    return np.where(mask[:,None,None]&mix[None,None,:],teacher,own)
