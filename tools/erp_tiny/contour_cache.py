"""Sample validation box profiles once. No annotations or source IDs are read by the extractor."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

try:
    from .audit import check, read, save
    from .contour import DIM, describe
    from .edge_audit import predictions
    from .edge_router import load
    from .fusion import IMAGES
    from .panorama_calibrate import decode
except ImportError:
    from audit import check, read, save
    from contour import DIM, describe
    from edge_audit import predictions
    from edge_router import load
    from fusion import IMAGES
    from panorama_calibrate import decode


IMAGES_HASH = '7683989cecc00eed180878ca2b0898bb07070fb11b9dfeacb8f67aac8267bc17'
VAL_HASH = '0909163e4f0e97de748f389ef2d02c5f190ac3b372f913b8af0c2453e83c1826'
JOBS = ('ag_student','ag_focus','ag_clip_dual','ag_dual')


def identity(root):
    check(sha256((root/'panorama_images.json').read_bytes()).hexdigest()==IMAGES_HASH and
          sha256((root/'style_val.npz').read_bytes()).hexdigest()==VAL_HASH, 'different image list')
    images = read(root/'panorama_images.json')
    with np.load(root/'style_val.npz',allow_pickle=False) as f:
        check([i['id'] for i in images]==f['ids'].tolist(),'mismatched raster order')
        signature = f['images'].item()
    inputs = dict(files=signature,metadata=IMAGES_HASH,cv2=cv2.__version__,code={
        name:sha256(Path(__file__).with_name(name+'.py').read_bytes()).hexdigest()
        for name in ('contour','contour_cache','panorama_calibrate')})
    return images,inputs


def select(rows,novel,sizes):
    ids,query,wh,frame = [],[],[],[]
    for k,row in enumerate(rows):
        if row['category_id'] in novel:
            x,y,w,h = row['bbox']
            ids.append(k)
            query.append([x,y,x+w,y+h])
            frame.append(row['image_id'])
            wh.append(sizes[row['image_id']])
    return np.asarray(ids,int),np.asarray(query,float),np.asarray(wh,int),np.asarray(frame,int)


def cache(root,name,rows):
    check(name in JOBS,'unrecognized experiment')
    images,inputs = identity(root)
    novel = set(load(root/'edge_scene.json')['novel'])
    sizes = {im['id']:(im['width'],im['height']) for im in images}
    path = root/('contour_'+name+'.npz')
    doc = read(path.with_suffix('.json'))
    check(doc['input']==inputs and doc['predictions']==read(root/name/'done.json')['predictions_sha256']
          and doc['cache']==sha256(path.read_bytes()).hexdigest(),'changed profiles')
    ids,q,s,frame = select(rows,novel,sizes)
    with np.load(path,allow_pickle=False) as f:
        check(all(np.array_equal(f[k],v) for k,v in [('indices',ids),('query',q),('shape',s),('image',frame)]),
              'prediction order changed')
        x = f['x']
        check(x.shape==(len(q),4,DIM) and np.isfinite(x).all(),'bad descriptors')
    return ids,q,s,frame,x,doc


def run(root):
    cv2.setNumThreads(1)
    images,inputs = identity(root)
    sizes = {im['id']:(im['width'],im['height']) for im in images}
    novel = set(load(root/'edge_scene.json')['novel'])
    collect,lookup = {},defaultdict(list)
    for name in JOBS:
        rows = predictions(root,name)
        if (root/('contour_'+name+'.json')).exists():
            print(name,cache(root,name,rows)[-1]['cache'])
            continue
        ids,q,s,frame = select(rows,novel,sizes)
        x = np.full((len(q),4,DIM),np.nan,np.float32)
        collect[name] = (ids,q,s,frame,x)
        for k,i in enumerate(frame):
            lookup[i].append((name,k))
    if not collect:
        return
    dig = sha256()
    seen = 0
    for j,im in enumerate(images,1):
        f = im['file_name']
        check(Path(f).name==f,'unsafe image path')
        dig.update(sha256((IMAGES/f).read_bytes()).digest())
        batch = lookup[im['id']]
        if not batch:
            continue
        pixels = decode(IMAGES,im)
        distinct,where = np.unique(np.stack([collect[key][1][k] for key,k in batch]),axis=0,return_inverse=True)
        profiles = describe(pixels,distinct)
        for ix,(key,k) in zip(where.ravel(),batch):
            collect[key][-1][k] = profiles[ix]
        seen += len(distinct)
        if j%100==0:
            save(root/'contour_val_progress.json',dict(images=j,unique=seen))
    check(dig.hexdigest()==inputs['files'],'unexpected validation bytes')
    for name,(ids,q,s,frame,x) in collect.items():
        path = root/('contour_'+name+'.npz')
        check(np.isfinite(x).all(),'uncalculated descriptors')
        with path.with_suffix('.partial').open('wb') as f:
            np.savez_compressed(f,indices=ids,query=q,shape=s,image=frame,x=x)
        path.with_suffix('.partial').replace(path)
        doc = dict(input=inputs,predictions=read(root/name/'done.json')['predictions_sha256'],
                   rows=len(q),cache=sha256(path.read_bytes()).hexdigest())
        save(path.with_suffix('.json'),doc)
        print(name,cache(root,name,predictions(root,name))[-1]['cache'],flush=True)
    save(root/'contour_val_progress.json',dict(images=len(images),unique=seen,done=True))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
