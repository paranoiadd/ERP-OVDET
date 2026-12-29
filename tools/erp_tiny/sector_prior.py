"""Panoramic sector priors from reliable Base detections. All labels are one-based.

The class confidence for a small object is updated using other categories in
the uncut image. At inference only the frozen coefficient table and detections
from the same student are needed. No detector calls or suppression here.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


MODES = ('global','sector','rotate','shuffle')
QUERIES = (np.arange(8)+.5)/8
RADIUS = .125
MIN_BASE = .1
STRENGTH = .5
LIMIT = np.log(2.)
CLASSES = 71
VERSION = 1


def nearby(query, anchors, cyclic):
    delta = np.asarray(anchors)[None,:] - np.asarray(query)[:,None]
    if cyclic:
        delta = (delta+.5)%1.-.5
    # A half-open window avoids counting exact boundary ties in both directions.
    return (delta>=-RADIUS) & (delta<RADIUS)


def cues(rows, query, w, h, base):
    """Per-class global maximum and local excess mass relative to the same image."""
    if min(w,h)<=0 or rows.ndim!=2 or rows.shape[1]!=6 or not np.all(np.isfinite(rows)):
        raise ValueError('invalid whole-image detections')
    if np.any(rows[:,0]!=np.floor(rows[:,0])) or np.any((rows[:,1]<0)|(rows[:,1]>1)):
        raise ValueError('invalid class or score')
    local = np.zeros((len(query),len(base)))
    peak = np.zeros(len(base))
    keep = np.isin(rows[:,0],base) & (rows[:,1]>=MIN_BASE)
    det = rows[keep]
    if len(det):
        cyclic = w==2*h
        pos = ((det[:,2]+det[:,4])/(2.*w)).clip(0.,1.)
        idx = np.searchsorted(base,det[:,0].astype(int))
        confidence = det[:,1].astype(float)
        np.maximum.at(peak,idx,confidence)
        total = np.bincount(idx,weights=confidence,minlength=len(base))
        # Mean across the eight training queries is zero even at planar edges.
        centered = nearby(query,pos,cyclic)-nearby(QUERIES,pos,cyclic).mean(0)
        weights = confidence*peak[idx]/total[idx]
        np.add.at(local.T,idx,(centered*weights).T)
    return np.column_stack((np.broadcast_to(peak,local.shape),local))


def odds(score, delta):
    """A single correction can multiply or divide the odds by at most two."""
    factor = np.exp(np.clip(STRENGTH*np.asarray(delta),-LIMIT,LIMIT))
    p = np.asarray(score,dtype=float)
    return (p*factor)/((1.-p)+p*factor)


@dataclass(frozen=True)
class SectorPrior:
    name: str
    novel: np.ndarray
    base: np.ndarray
    weights: np.ndarray
    offset: np.ndarray

    def adjust(self, detections, native, width, height):
        if (detections.ndim!=2 or detections.shape[1]!=6 or not np.isfinite(detections).all() or
                np.any((detections[:,1]<0)|(detections[:,1]>1)) or
                np.any(detections[:,0]!=np.floor(detections[:,0])) or
                np.any((detections[:,0]<1)|(detections[:,0]>CLASSES)) or
                np.any((native[:,0]<1)|(native[:,0]>CLASSES))):
            raise ValueError('expected one-based COCO numbers and probabilities')
        out = detections.astype(np.float64,copy=True)
        selected = np.isin(out[:,0],self.novel)
        if selected.any():
            these = out[selected]
            which = np.searchsorted(self.novel,these[:,0].astype(int))
            centers = ((these[:,2]+these[:,4])/(2.*width)).clip(0.,1.)
            x = cues(native,centers,width,height,self.base)
            residual = np.sum(x*self.weights.T[which],axis=1)+self.offset[which]
            out[selected,1] = odds(these[:,1],residual)
        # Preserve per-image row identity for post-hoc paired comparisons.
        return out


def load_table(path,mode,expected=None):
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    doc = json.loads(raw)
    if ((expected is not None and expected!=digest) or doc['version']!=VERSION or
            set(doc['models'])!=set(MODES) or mode not in MODES or
            doc['params']!=dict(queries=QUERIES.tolist(),radius=RADIUS,min_base=MIN_BASE,
                                strength=STRENGTH,limit=float(LIMIT))):
        raise ValueError('wrong sector calibration')
    novel = np.asarray(doc['novel'],int)
    base = np.asarray(doc['base'],int)
    model = doc['models'][mode]
    coef = np.asarray(model['coef'],float)
    bias = np.asarray(model['offset'],float)
    if (len(novel)!=18 or len(base)!=53 or sorted([*novel,*base])!=list(range(1,CLASSES+1))
            or np.any(np.diff(novel)<=0) or np.any(np.diff(base)<=0) or
            coef.shape!=(2*len(base),len(novel)) or bias.shape!=(len(novel),)
            or not np.isfinite(coef).all() or not np.isfinite(bias).all() or
            (mode=='global' and np.any(coef[len(base):]!=0))):
        raise ValueError('unexpected sector parameters')
    return SectorPrior(mode,novel,base,coef,bias), digest
