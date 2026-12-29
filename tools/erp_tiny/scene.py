"""Use only Base training boxes to predict the need for a second detail scale."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .context import TRAIN
    from .geometry import canonical_short
    from .size_policy import choose_size
except ImportError:
    from context import TRAIN
    from geometry import canonical_short
    from size_policy import choose_size


TRAIN_SHA='97b404c2d7962a9bd7d4ad9d2ba87b6cdcc10abb56fce220d25f1f409d668df0'


@dataclass(frozen=True)
class SceneDemand:
    effect: np.ndarray
    prior: float

    @classmethod
    def estimate(cls,images,annotations,n):
        rows={im['id']:i for i,im in enumerate(images)}
        counts=np.zeros((len(rows),2))
        presence=np.zeros((len(rows),n+1))
        for gt in annotations:
            if gt.get('iscrowd'):
                continue
            i=rows[gt['image_id']]
            im=images[i]
            k=gt['category_id']
            if not 0<k<=n:
                raise ValueError('category out of bounds')
            _,_,w,h=gt['bbox']
            s=canonical_short([[0,0,w,h]],im['width'],im['height'])[0]
            counts[i]+=np.array([s<16,1])
            if s>=24:
                presence[i,k]=1
        keep=counts[:,1]>0
        if not keep.any():
            raise ValueError('no usable training observations')
        counts=counts[keep]
        presence=presence[keep]
        # A dense frame should not have more influence than the rest of its scene.
        rate=counts[:,0].sum()/counts[:,1].sum()
        frac=(counts[:,0]+2*rate)/(counts[:,1]+2)
        prior=float(frac.mean())
        effect=(presence.T@(frac-prior))/(presence.sum(0)+20)
        return cls(effect,prior)

    def score(self,boxes,w,h,zero_based=False):
        if not len(boxes):
            return 0.
        labels=boxes[:,0].astype(int)+int(zero_based)
        if min(labels)<1 or max(labels)>=len(self.effect) or not np.isfinite(boxes).all():
            raise ValueError('unknown categories or invalid scores')
        # Count each reliable, resolvable anchor category once. Novel classes
        # absent from the Base table have exactly zero weight.
        support=np.zeros_like(self.effect)
        valid=(boxes[:,1]>=.10)&(canonical_short(boxes[:,2:],w,h)>=24)
        np.maximum.at(support,labels[valid],boxes[valid,1])
        return float(self.effect@support)

    def decide(self,boxes,w,h,zero_based=False):
        chosen=choose_size(w,h,'triple')
        if chosen in ('native','triple'):
            return chosen
        return 'adjacent' if self.score(boxes,w,h,zero_based)>0 else chosen


def export(path):
    raw=TRAIN.read_bytes()
    if sha256(raw).hexdigest()!=TRAIN_SHA:
        raise ValueError('unexpected training split')
    train=json.loads(raw)
    vocab=[c['name'] for c in train['categories']]
    novel={k for group in json.loads((TRAIN.parents[1]/'manifests/split_rules.json').read_bytes())['cohorts'].values()
           for k in group}
    if any(gt['category_id'] in novel for gt in train['annotations']):
        raise ValueError('novel supervision in Base table')
    model=SceneDemand.estimate(train['images'],train['annotations'],len(vocab))
    payload=dict(classes=vocab,train=TRAIN_SHA,images=len(train['images']),
                 effect=model.effect.tolist(),prior=model.prior)
    path=Path(path)
    if not path.exists():
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n')
    stored,digest=restore(path,vocab)
    np.testing.assert_allclose(stored.effect,model.effect,rtol=1e-12,atol=1e-14)
    if stored.prior!=model.prior:
        raise ValueError('different shrinkage prior')
    print(path.name,digest,'training prior',model.prior)
    return stored,digest


def restore(path,classes,expected=None):
    raw=Path(path).read_bytes()
    digest=sha256(raw).hexdigest()
    row=json.loads(raw)
    effect=np.asarray(row['effect'],dtype=np.float64)
    if ((expected and digest!=expected) or row['train']!=TRAIN_SHA or row['images']!=2865 or
            tuple(row['classes'])!=tuple(classes) or effect.shape!=(len(classes)+1,) or
            not np.isfinite(effect).all() or max(np.abs(effect))>1 or not 0<=row['prior']<=1):
        raise ValueError('wrong training identity or class order')
    return SceneDemand(effect,float(row['prior'])),digest
