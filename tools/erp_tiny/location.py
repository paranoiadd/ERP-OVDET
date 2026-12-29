"""Estimate P(position | class, apparent size) / P(position | apparent size) on train only."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .context import OLD_DIGEST, TEACHER, TRAIN
    from .geometry import canonical_short
except ImportError:
    from context import OLD_DIGEST, TEACHER, TRAIN
    from geometry import canonical_short


BINS = 16
SCALES = np.arange(2,9)
MODES = ('conditional','height','horizontal','shuffle')


def observations():
    """One vote per image and class, split across its instances."""
    raw, boxes = TRAIN.read_bytes(), TEACHER.read_bytes()
    data, teacher = json.loads(raw), json.loads(boxes)
    if (sha256(boxes).hexdigest()!=OLD_DIGEST or
            sha256(raw).hexdigest()!=teacher['info']['train_sha256'] or
            data['images']!=teacher['images'] or data['categories']!=teacher['categories']):
        raise ValueError('training labels or teacher identity')
    rules = json.loads((TRAIN.parents[1]/'manifests/split_rules.json').read_bytes())
    novel = {i for group in rules['cohorts'].values() for i in group}
    images = {im['id']:(im['width'],im['height']) for im in data['images']}
    if len(images)!=2865 or len(novel)!=18 or [c['id'] for c in data['categories']]!=list(range(1,72)):
        raise ValueError('expected ERP v2')
    samples = []
    for source, labels in enumerate((data['annotations'],teacher['annotations'])):
        for a in labels:
            label = a['category_id']
            if not source and label in novel:
                raise ValueError('unexpected human novel label')
            if a.get('iscrowd'):
                continue
            if source and (label not in novel or a['score']<(.18 if len(set(a['views']))>=2 else .35)):
                continue
            i = a['image_id']
            w,h = images[i]
            x,y,bw,bh = a['bbox']
            if min(bw,bh)<=0:
                continue
            ratio = min(1333/w,800/h)
            short = min(bw*(int(w*ratio+.5)/w),bh*(int(h*ratio+.5)/h))
            samples.append((i,label,(x+.5*bw)/w,(y+.5*bh)/h,short))
    counts = Counter((i,label) for i,label,*_ in samples)
    array = np.asarray([[label,x,y,s,1/counts[i,label]] for i,label,x,y,s in samples])
    return array, [c['name'] for c in data['categories']], teacher['info']['train_sha256']


def kernels(coordinates,n,periodic,sigma):
    dx = np.abs(coordinates[:,None]-(np.arange(n)+.5))
    if periodic:
        dx = np.minimum(dx,n-dx)
    weights = np.exp(-.5*(dx/sigma)**2)
    return weights/weights.sum(1,keepdims=True)


@dataclass(frozen=True)
class Location:
    mode: str
    log_ratio: np.ndarray

    @classmethod
    def estimate(cls, samples, classes, mode='conditional'):
        if mode not in MODES or samples.ndim!=2 or samples.shape[1]!=5 or len(samples)==0:
            raise ValueError('expected class, center x/y, size and weight')
        label,x,y,short,weight = samples.T
        if (not np.isfinite(samples).all() or np.any(label!=label.astype(int)) or
                label.min()<1 or label.max()>classes or min(short.min(),weight.min())<=0):
            raise ValueError('invalid observations')
        # One octave per scale bin. All inference uses the native input as its ruler.
        scale = np.clip(np.log2(short),SCALES[0],SCALES[-1])-SCALES[0]
        coord = np.clip((x if mode=='horizontal' else y),0,1).copy()
        if mode=='shuffle':
            rng = np.random.default_rng(3407)
            # Break class-height correlation within each size bin, retaining label counts.
            for k in range(len(SCALES)):
                ix = np.flatnonzero(np.rint(scale)==k)
                coord[ix] = rng.permutation(coord[ix])
        location = kernels(coord*BINS,BINS,mode=='horizontal',1.)
        bins = kernels(scale+.5,len(SCALES),False,.8)
        if mode=='height':
            bins.fill(1.)
        hist = np.zeros((classes+1,len(SCALES),BINS))
        for label_id in np.unique(label.astype(int)):
            idx = label==label_id
            hist[label_id] = bins[idx].T @ (location[idx]*weight[idx,None])
        pooled = hist.sum(0)+1e-6
        pooled /= pooled.sum(1,keepdims=True)
        # Shrink unsupported class-size bins to neutrality, not to the equator.
        density = (hist+20*pooled)/(hist.sum(2,keepdims=True)+20)
        return cls(mode,np.clip(np.log(density/pooled),-np.log(9.),np.log(9.)))

    def adjust(self,boxes,w,h,zero_based=False):
        result = boxes.copy()
        if not len(boxes):
            return result
        labels = boxes[:,0].astype(int)+int(zero_based)
        if (min(w,h)<=0 or labels.min()<1 or labels.max()>=len(self.log_ratio) or
                not np.isfinite(boxes).all() or np.any(boxes[:,1]<0) or np.any(boxes[:,1]>1)):
            raise ValueError('invalid detection')
        short = canonical_short(boxes[:,2:],w,h)
        horizontal = self.mode=='horizontal'
        center = (boxes[:,2]+boxes[:,4])/(2*w) if horizontal else (boxes[:,3]+boxes[:,5])/(2*h)
        u = np.clip(np.log2(np.maximum(short,1)),SCALES[0],SCALES[-1])-SCALES[0]
        v = center*BINS-.5
        if not horizontal:
            v = np.clip(v,0,BINS-1)
        i,j = np.floor(u).astype(int),np.floor(v).astype(int)
        a,b = u-i,v-j
        def interp(k):
            return ((1-b)*self.log_ratio[labels,k,j%BINS]+b*self.log_ratio[labels,k,(j+1)%BINS])
        log_lift = (1-a)*interp(i)+a*interp(np.minimum(i+1,len(SCALES)-1))
        # Temper the likelihood factor because the detector already sees pixels around the box.
        q = np.exp(.5*log_lift)
        p = boxes[:,1]
        result[:,1] = p*q/(1-p+p*q)
        return result


def export(path):
    values, classes, train = observations()
    model = Location.estimate(values,len(classes))
    data = dict(classes=classes,teacher_sha256=OLD_DIGEST,train_sha256=train,
                mode=model.mode,log_ratio=model.log_ratio.tolist())
    path=Path(path)
    if not path.exists():
        with path.open('x',encoding='utf8') as f:
            f.write(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    result,digest = restore(path,classes)
    np.testing.assert_allclose(result.log_ratio,model.log_ratio,rtol=1e-11,atol=1e-12)
    print(path.name,len(values),digest)
    return result,digest


def restore(path,classes,expected=None):
    raw=Path(path).read_bytes()
    digest=sha256(raw).hexdigest()
    data=json.loads(raw)
    values=np.asarray(data['log_ratio'],dtype=float)
    if ((expected is not None and expected!=digest) or data['teacher_sha256']!=OLD_DIGEST or
            tuple(classes)!=tuple(data['classes']) or data['mode']!='conditional' or
            values.shape!=(len(classes)+1,len(SCALES),BINS) or not np.isfinite(values).all() or
            np.max(np.abs(values))>np.log(9.)+1e-12):
        raise ValueError('wrong vocabulary or geometry table')
    return Location(data['mode'],values),digest
