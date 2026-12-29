"""Calibrate two detector score scales on manual Base annotations from training images."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .base_views import manifest, unpack
    from .context import TRAIN
    from .cross_model import COLUMNS, DEPTH, TRAIN_TEACHER, VIEWS, features, load_model
    from .fit_quality import fit, labels, log_loss, training_records, weight_by_class
    from .fit_sector_prior import VIEWS as CACHE
    from .fusion import by_image, nms
    from .quality import REFERENCE, vote
    from .scene import TRAIN_SHA
except ImportError:
    from base_views import manifest, unpack
    from context import TRAIN
    from cross_model import COLUMNS, DEPTH, TRAIN_TEACHER, VIEWS, features, load_model
    from fit_quality import fit, labels, log_loss, training_records, weight_by_class
    from fit_sector_prior import VIEWS as CACHE
    from fusion import by_image, nms
    from quality import REFERENCE, vote
    from scene import TRAIN_SHA


ROOT = Path(__file__).resolve().parents[2]
TRAIN_BOXES = ROOT/'data/metadata/erp_v2_world_train.json'


def inputs(root):
    images = manifest()
    held, novel, gt = training_records()
    path = root/'base_views/base_views.npz'
    info = json.loads((path.parent/'done.json').read_bytes())
    raw = TRAIN_BOXES.read_bytes()
    data = json.loads(raw)
    if (sha256(raw).hexdigest()!=TRAIN_TEACHER or sha256(path.read_bytes()).hexdigest()!=CACHE
            or info['views_sha256']!=CACHE or info['input_sha256']!=REFERENCE
            or info['train_sha256']!=TRAIN_SHA or info['job']['profile']!='base_views'
            or data['images']!=images or data['info']['train_sha256']!=TRAIN_SHA
            or data['categories']!=json.loads(TRAIN.read_bytes())['categories']):
        raise ValueError('wrong paired training observations')
    detections = by_image(data['annotations'])
    with np.load(path,allow_pickle=False) as f:
        packed = dict(f)
    empty = np.empty((0,6))
    for im,views,raw in unpack(images,packed):
        key,w,h = im['id'],im['width'],im['height']
        if not gt[key]:
            continue
        a = vote(raw,views,w,h)
        b = nms(detections.get(key,empty))
        yield (a,b),w,h,np.asarray(gt[key]),novel,held[key]


def samples(root):
    rows = {name:[] for name in VIEWS}
    images = 0
    for detections,w,h,truth,novel,held in inputs(root):
        images += 1
        for j,name in enumerate(VIEWS):
            x,y = detections[j],detections[1-j]
            keep = ~np.isin(x[:,0],novel)
            if not keep.any():
                continue
            feats = features(x,y,w,h)[keep]
            target = labels(x[keep],truth).mean(1)
            cls = x[keep,0].astype(int)
            rows[name].append((feats,target,cls,np.full(len(cls),held,bool)))
    return {k:[np.concatenate(v) for v in zip(*r)] for k,r in rows.items()},novel,images


def learn(root):
    rows,novel,images = samples(root)
    out = dict(teacher_sha256=TRAIN_TEACHER,train_sha256=TRAIN_SHA,views_sha256=CACHE,
               train_images=2865,used=images,student_sha256=REFERENCE,excluded=novel,
               columns=list(COLUMNS),depth=DEPTH,code={},fits={},holdout={})
    for name in ('fit_cross_model','cross_model','fit_quality','geometry','quality',
                 'fusion','consensus','base_views'):
        out['code'][name+'.py'] = sha256(Path(__file__).with_name(name+'.py').read_bytes()).hexdigest()
    for tag,(x,target,cls,held) in rows.items():
        if np.isin(cls,novel).any() or x.shape!=(len(target),len(COLUMNS)):
            raise ValueError('unexpected training label or feature count')
        fits,report = {},{}
        for mode,stop in DEPTH.items():
            # The existing 18-column ridge solver only uses numeric inputs and the active depth.
            check = fit(x[~held],target[~held],weight_by_class(cls[~held]),stop)
            z = x[held]@check
            report[mode] = float(log_loss(z,target[held]).mean())
            fits[mode] = fit(x,target,weight_by_class(cls),stop).tolist()
        out['fits'][tag] = fits
        out['holdout'][tag] = dict(loss=report,rows=len(x),held=int(held.sum()),base_categories=len(set(cls)))
        print(tag,out['holdout'][tag],flush=True)
    body = (json.dumps(out,sort_keys=True,allow_nan=False,indent=2)+'\n').encode('utf8')
    path = root/'cross_model.json'
    if path.exists():
        if path.read_bytes()!=body:
            raise ValueError('existing coefficients differ')
    else:
        with path.open('xb') as stream:
            stream.write(body)
    _,digest = load_model(path,sha256(body).hexdigest())
    print(images,'images',digest)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    learn(**vars(cli.parse_args()))
