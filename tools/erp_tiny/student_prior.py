"""Optional scene calibration for the existing nested-view student detector."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from .nested import PROFILES as CORE
    from .sector_prior import MODES, load_table
    from .sector_size import MODES as SIZES, load_scale
except ImportError:
    from nested import PROFILES as CORE
    from sector_prior import MODES, load_table
    from sector_size import MODES as SIZES, load_scale


@dataclass(frozen=True)
class Choice:
    parent: str
    mode: str


# Keep the uncalibrated methods unchanged. The lookup is also used in the CPU audit.
PARENTS = dict(band='combo_nested_band_joint',
               budget='combo_nested_budget_band_joint',
               thin='combo_nested_resthin_pair',
               full='combo_nested_resfull_pair',
               box='combo_nested_budget_band_box',
               narrow='combo_nested_budget_thin_joint')
PRIOR = {'combo_nested_prior_'+name+'_'+mode:Choice(parent,mode)
         for name,parent in PARENTS.items() for mode in (*MODES,*SIZES)}
# Selection acts before truncation. Keep it distinct from a score-only replay.
SELECTION = {'combo_nested_prior_'+name+'_'+mode:Choice(parent,mode)
             for name,parent in PARENTS.items() if name in ('band','budget','full','thin')
             for mode in ('sector_late','protected')}
CALIBRATED = {**PRIOR,**SELECTION}
PROFILES = {**CORE,**{k:CORE[c.parent] for k,c in CALIBRATED.items()}}


def parent_key(job, entries):
    """Find the unique detector-only run to be rescored, independent of directory names."""
    target = CALIBRATED[job['profile']].parent
    valid = [item['id'] for item in entries if item['profile']==target and item['action']=='infer'
             and all(item[k]==job[k] for k in ('source','seed','config'))]
    if len(valid)!=1:
        raise ValueError('need exactly one uncalibrated reference for '+job['id'])
    return valid[0]


def load_prior(key, root, expected=None):
    """The complete size model depends on both tables, including at verification."""
    item = CALIBRATED[key]
    root = Path(root)
    prior, sha = load_table(root/'sector_prior.json','sector' if item.mode in SIZES or key in SELECTION else item.mode)
    proof = dict(sector_sha256=sha)
    if item.mode in SIZES:
        prior, proof['sector_size_sha256'] = load_scale(root/'sector_size.json',item.mode)
    if expected is not None and proof!=expected:
        raise ValueError('frozen sector tables changed')
    return prior, proof


def adjust(prior, boxes, native, w, h, *, zero_based):
    """Do the float32 detector export before rescoring, just as for independent replay."""
    if boxes.ndim!=2 or native.ndim!=2 or boxes.shape[1]!=6 or native.shape[1]!=6:
        raise ValueError('expected class, score and xyxy')
    values = boxes.astype(np.float32).astype(float)
    coarse = native.astype(float,copy=True)
    if zero_based:
        values[:,0] += 1
        coarse[:,0] += 1
    result = prior.adjust(values,coarse,w,h)
    if zero_based:
        result[:,0] -= 1
    return result


def reconsider(key,prior,raw,w,h,model,quality,*,zero_based):
    """Fuse the original views, adjust scores for the whole pool, then select at most 100."""
    try:
        from .admission import SETTINGS, expand, select
    except ImportError:
        from admission import SETTINGS, expand, select
    if key not in SELECTION or len(raw)!=1+len(PROFILES[key].specs(w,h)):
        raise ValueError('unexpected admission profile or view count')
    mode = SETTINGS[SELECTION[key].mode]
    head,extra = expand(PROFILES[key],raw,w,h,model,quality)
    n = len(head)
    scores = adjust(prior,np.concatenate((head,extra)),raw[0],w,h,
                    zero_based=zero_based).astype(np.float32).astype(float)
    novel = np.asarray(prior.novel)-int(zero_based)
    keep = select(scores[:n],scores[n:],w,h,novel,mode)
    result = scores[keep]
    if mode.protected:
        original = head[~np.isin(head[:,0],novel)].astype(np.float32)
        if not np.array_equal(result[~np.isin(result[:,0],novel)],original):
            raise ValueError('lost protected Base output')
    return result


def check_common(reference, candidate, parent):
    """Demand the same model, seed and image pipeline before comparing final scores."""
    a,b = reference['job'],candidate['job']
    if (b['profile'] not in CALIBRATED or a['profile']!=CALIBRATED[b['profile']].parent or a['id']!=parent
            or a['action']!='infer' or b['action']!='infer'
            or any(a[k]!=b[k] for k in ('source','seed','config'))
            or any(reference.get(k)!=candidate.get(k) for k in
                   ('input_sha256','windows','box_sha256','calibration_sha256'))
            or not candidate.get('input_sha256') or not candidate.get('windows')):
        raise ValueError('different detector conditions or view count')
