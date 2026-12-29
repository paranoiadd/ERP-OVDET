"""Test how well global and directional class cues transfer to small detections."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .geometry import canonical_short
    from .sector_prior import SectorPrior, cues, load_table, odds
except ImportError:
    from geometry import canonical_short
    from sector_prior import SectorPrior, cues, load_table, odds


MODES = ('size_global','size_sector','size_shuffle','size_mix')


def fraction(boxes,w,h):
    """Use the small branch below 16 native pixels, blend smoothly up to 32."""
    return np.clip((32.-canonical_short(boxes,w,h))/16.,0.,1.)


@dataclass(frozen=True)
class ScalePrior:
    general: SectorPrior
    small: SectorPrior
    mix: float = 1.

    def adjust(self,detections,native,width,height):
        first = self.general
        out = first.adjust(detections,native,width,height)
        selected = np.isin(detections[:,0],first.novel)
        if not selected.any():
            return out
        gates = fraction(detections[:,2:],width,height)*self.mix
        ix = np.flatnonzero(selected & (gates>0))
        if len(ix):
            det = detections[ix]
            k = np.searchsorted(first.novel,det[:,0].astype(int))
            pos = ((det[:,2]+det[:,4])/(2.*width)).clip(0.,1.)
            x = cues(native,pos,width,height,first.base)
            def residual(model):
                return np.sum(x*model.weights.T[k],axis=1)+model.offset[k]
            vote = gates[ix]
            delta = residual(first)*(1.-vote)+residual(self.small)*vote
            out[ix,1] = odds(det[:,1],delta)
        return out


def load_scale(path,mode,expected=None):
    path = Path(path)
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    doc = json.loads(raw)
    if (mode not in MODES or (expected and expected!=digest) or doc['side']!=32
            or set(doc['models'])!={'size_global','size_sector','size_shuffle'}):
        raise ValueError('invalid size calibration')
    ref,_ = load_table(path.parent/'sector_prior.json','global' if mode=='size_global' else 'sector',
                       doc['general_sha256'])
    entry = doc['models']['size_sector' if mode=='size_mix' else mode]
    weights,bias = np.array(entry['coef']), np.array(entry['offset'])
    if (weights.shape!=ref.weights.shape or bias.shape!=ref.offset.shape or
            not np.isfinite(weights).all() or not np.isfinite(bias).all() or
            (mode=='size_global' and np.any(weights[len(ref.base):]))):
        raise ValueError('wrong coefficient shape or value')
    small = SectorPrior(mode,ref.novel,ref.base,weights,bias)
    return ScalePrior(ref,small,.5 if mode=='size_mix' else 1.),digest
