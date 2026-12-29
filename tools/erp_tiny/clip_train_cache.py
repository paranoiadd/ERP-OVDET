"""Build CPU features for visual calibration only on training images, with restart support."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np

try:
    from .audit import check, read, save
    from .clip_cache import forward, key, read_vec, stamp
    from .clip_patch import load_clip, patch
    from .fit_shape_prior import (REFERENCE, TEACHERS, TRAIN_SHA, VIEWS, labels, manifest,
                                  positive, training_records, unpack, vote)
    from .fusion import IMAGES
except ImportError:
    from audit import check, read, save
    from clip_cache import forward, key, read_vec, stamp
    from clip_patch import load_clip, patch
    from fit_shape_prior import (REFERENCE, TEACHERS, TRAIN_SHA, VIEWS, labels, manifest,
                                 positive, training_records, unpack, vote)
    from fusion import IMAGES


TRAIN = IMAGES.parent/'train'
COLS = ('image','held','novel','category','score','left','top','right','bottom',
        'width','height','match50','match')
SEED = 3407
BASE_RATE = .125


def training_views(root):
    images = manifest()
    split,novel,truth = training_records()
    path = root/'base_views/base_views.npz'
    info = read(path.parent/'done.json')
    raw = (root/'micro/teacher.json').read_bytes()
    model = json.loads(raw)
    check(sha256(raw).hexdigest()==TEACHERS['micro'] and model['images']==images and
          model['info']['train_sha256']==TRAIN_SHA and sha256(path.read_bytes()).hexdigest()==VIEWS and
          info['views_sha256']==VIEWS and info['job']['profile']=='base_views' and
          info['input_sha256']==REFERENCE and info['train_sha256']==TRAIN_SHA,'incorrect training materials')
    pseudo = defaultdict(list)
    for r in model['annotations']:
        if r['category_id'] in novel and positive(r):
            x,y,w,h = r['bbox']
            pseudo[r['image_id']].append([r['category_id'],x,y,x+w,y+h])
    check(sum(map(len,pseudo.values()))==18604 and len(images)==2865,'different training observations')
    rng = np.random.default_rng(SEED)
    with np.load(path,allow_pickle=False) as f:
        packed = dict(f)
    for im,views,raw in unpack(images,packed):
        i,w,h = im['id'],im['width'],im['height']
        det = vote(raw,views,w,h)
        mask = np.isin(det[:,0],novel)
        targets = np.zeros((len(det),10))
        for active,gt in ((mask,pseudo[i]),(~mask,truth[i])):
            if gt and active.any():
                targets[active] = labels(det[active],np.asarray(gt))
        # Label all detections before sub-sampling so Base positives are not reassigned.
        pick = mask | (bool(truth[i]) & (rng.random(len(det))<BASE_RATE))
        n = len(det)
        examples = np.column_stack((np.full(n,i),np.full(n,split[i]),mask,det,
                                    np.full(n,w),np.full(n,h),targets[:,0],targets.mean(1)))
        yield im,examples[pick]


def identity():
    return dict(stamp(),checkpoint=REFERENCE,train_sha256=TRAIN_SHA,views_sha256=VIEWS,
                teacher_sha256=TEACHERS['micro'],seed=SEED,base_rate=BASE_RATE,columns=list(COLS),
                native_code=sha256(Path(__file__).read_bytes()).hexdigest(),kind='tangent')


def box(row):
    x,y,u,v = row[5:9]
    return tuple(float(z) for z in (x,y,u-x,v-y))


def valid(rows):
    check(rows.ndim==2 and rows.shape[1]==len(COLS) and np.isfinite(rows).all() and
          np.all(rows[:,5:7]>=-.01) and np.all(rows[:,7:9]<=rows[:,9:11]+.01) and
          np.all(rows[:,7:9]>rows[:,5:7]),'wrong training crops')
    sub = rows[rows[:,2]==1]
    check(len(sub)==60201 and int(sub[:,11].sum())==14372,'changed proxy agreement')
    check(sub[:,1].sum()==11766 and (sub[:,1]*sub[:,11]).sum()==2853,'wrong training holdout')


def describe(rows):
    print('rows',len(rows),'novel',int(rows[:,2].sum()),'held',int(rows[:,1].sum()),
          'Base positives',int(rows[rows[:,2]==0,11].sum()),flush=True)


def load(root):
    folder = root/'clip_cache'
    path = folder/'training.npz'
    info = read(folder/'training.json')
    check(info['inputs']==identity() and info['npz_sha256']==sha256(path.read_bytes()).hexdigest(),
          'changed training crops')
    with np.load(path,allow_pickle=False) as f:
        rows,vec = f['samples'],f['vectors']
    valid(rows)
    check(vec.shape==(len(rows),512) and np.allclose(np.linalg.norm(vec,axis=1),1.,atol=2.e-6),
          'unexpected normalized training vectors')
    return rows,vec,info


def run(root,inspect=False,threads=2,batch=32):
    import torch
    check(1<=threads<=4 and 1<=batch<=64,'invalid CPU settings')
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    folder = root/'clip_cache'
    folder.mkdir(exist_ok=True)
    if (folder/'training.json').exists():
        describe(load(root)[0])
        return
    examples = list(training_views(root))
    rows = np.concatenate([group for _,group in examples])
    valid(rows)
    describe(rows)
    if inspect:
        return
    inputs = identity()
    db = sqlite3.connect(folder/('train_'+sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()+'.sqlite'))
    try:
        db.execute('CREATE TABLE IF NOT EXISTS crop(id BLOB PRIMARY KEY,vec BLOB,checksum BLOB)')
        visual = load_clip().visual
        seen,keys,crops,requested = set(),[],[],[]
        start = time.monotonic()
        images = sha256()
        for n,(im,group) in enumerate(examples):
            i,w,h,name = im['id'],im['width'],im['height'],im['file_name']
            check(Path(name).name==name,'invalid training file')
            raw = (TRAIN/name).read_bytes()
            sha = sha256(raw).hexdigest()
            images.update(json.dumps([i,name,w,h,sha]).encode())
            rgb = None
            for row in group:
                bbox = box(row)
                k = key(sha,w,h,bbox,'tangent')
                requested.append(k)
                if k in seen or read_vec(db,k) is not None:
                    continue
                if rgb is None:
                    bgr = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                    check(bgr is not None and bgr.shape==(h,w,3),'unexpected training dimensions')
                    rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                keys.append(k)
                seen.add(k)
                crops.append(patch(rgb,bbox,'tangent'))
                if len(keys)==batch:
                    forward(db,visual,crops,keys)
            if n%20==0:
                save(folder/'train_progress.json',dict(images=n+1,seen=len(requested),total=len(rows),
                     new=len(seen)-len(crops),seconds=time.monotonic()-start))
        if keys:
            forward(db,visual,crops,keys)
        features = np.empty((len(requested),512),np.float32)
        for i,k in enumerate(requested):
            features[i] = read_vec(db,k)
        file = folder/'training.npz'
        with file.with_suffix('.partial').open('wb') as f:
            np.savez(f,samples=rows,vectors=features)
        file.with_suffix('.partial').replace(file)
        del features
        save(folder/'training.json',dict(inputs=inputs,images_sha256=images.hexdigest(),
             npz_sha256=sha256(file.read_bytes()).hexdigest(),rows=len(rows),unique=len(set(requested)),
             newly_encoded=len(seen),seconds=time.monotonic()-start))
        print(len(load(root)[0]),'training candidates verified')
    finally:
        db.close()


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--inspect',action='store_true')
    cli.add_argument('--threads',type=int,default=2)
    cli.add_argument('--batch',type=int,default=32)
    run(**vars(cli.parse_args()))
