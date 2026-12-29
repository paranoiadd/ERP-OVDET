"""Sample synthetic perturbations of train_base and held-out actual Base detections."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

try:
    from .audit import V2, check, read, save
    from .contour import DIM, PARAMS, describe, perturb, target
    from .fit_edge_scene import examples
    from .fit_quality import training_records
    from .fusion import IMAGES
    from .ray_model import STYLE
    from .scene_style import load_model
except ImportError:
    from audit import V2, check, read, save
    from contour import DIM, PARAMS, describe, perturb, target
    from fit_edge_scene import examples
    from fit_quality import training_records
    from fusion import IMAGES
    from ray_model import STYLE
    from scene_style import load_model


def identity(root):
    inputs = {'train_sha256':sha256((V2/'annotations/train_base.json').read_bytes()).hexdigest(),
              'code':{k+'.py':sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                      for k in ('contour','contour_train_data','fit_edge_scene','fit_edge_regression',
                                'fit_quality','fit_cross_model')},'style':STYLE,'cv2':cv2.__version__}
    style = load_model(root/'scene_style.json',STYLE)
    check(sha256((root/'style_train.npz').read_bytes()).hexdigest()==style['train'],'unverified raster order')
    with np.load(root/'style_train.npz',allow_pickle=False) as f:
        inputs['images'] = f['images'].item()
    return inputs


def load(root):
    info = read(root/'contour_train.json')
    f = root/'contour_train.npz'
    check(info['parameters']==PARAMS and info['inputs']==identity(root)
          and sha256(f.read_bytes()).hexdigest()==info['data_sha256'],'training inputs changed')
    with np.load(f,allow_pickle=False) as out:
        samples,x = out['rows'],out['x']
    check(x.shape==(len(samples),4,DIM) and np.isfinite(x).all() and np.isfinite(samples).all(),
          'invalid cached descriptors')
    return samples,x,info


def run(root):
    cv2.setNumThreads(1)
    path = root/'contour_train.npz'
    if path.exists() and (root/'contour_train.json').exists():
        print(load(root)[2]['data_sha256'])
        return
    inputs = identity(root)
    split,novel,truth = training_records()
    base,nov,index,detectors = examples(root)
    check(nov==novel and not set(base)&set(novel),'different taxonomy')
    held = index[:,1].astype(bool)
    frames = {}
    for tag,name in enumerate(('student','teacher'),1):
        _,idx,rows,offset,_,_,_ = detectors[name]
        valid = held[idx]
        for position in np.unique(idx[valid]):
            mask = idx==position
            selected = rows[mask,2:]
            gt = selected+offset[mask]*np.tile(selected[:,2:]-selected[:,:2],(1,2))
            frames[position,tag] = selected,gt,rows[mask,0]
    rng = np.random.default_rng(PARAMS['seed'])
    images = read(V2/'annotations/train_base.json')['images']
    digest = sha256()
    position = 0
    features,records = [],[]
    for n,im in enumerate(images):
        i,w,h = im['id'],im['width'],im['height']
        f = im['file_name']
        check(Path(f).name==f,'unexpected file name')
        raw = (IMAGES.parent/'train'/f).read_bytes()
        digest.update(sha256(raw).digest())
        if not truth[i]:
            continue
        image = cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        check(image.shape==(h,w,3) and split[i]==held[position],'mismatched image')
        manual = np.array(truth[i])
        boxes = manual[:,1:]
        parts = [(0,perturb(boxes,w,h,rng),boxes,manual[:,0])]
        for k in (1,2):
            if (position,k) in frames:
                parts.append((k,*frames[position,k]))
        current = []
        for role,query,gt,labels in parts:
            check(np.isin(labels,base).all() and (role==0 or held[position]),'unavailable target')
            prefix = np.tile([i,split[i],role,w,h],(len(gt),1))
            records.append(np.column_stack((prefix,labels,query,gt,target(query,gt))))
            current.append(query)
        features.append(describe(image,np.concatenate(current)))
        position += 1
        if position%250==0:
            save(root/'contour_progress.json',dict(images=position,rows=sum(map(len,features))))
    check(position==2731 and digest.hexdigest()==inputs['images'],'training image identity changed')
    x,rows = np.concatenate(features),np.concatenate(records)
    counts = [int((rows[:,2]==k).sum()) for k in range(3)]
    check(counts==[51897,7732,4298] and x.shape==(sum(counts),4,DIM),'different populations')
    with path.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream,rows=rows,x=x)
    path.with_suffix('.partial').replace(path)
    doc = dict(inputs=inputs,parameters=PARAMS,counts=counts,
               columns=['image_id','held','role','width','height','category',
                        'x1','y1','x2','y2','tx1','ty1','tx2','ty2','dl','dt','dr','db'],
               data_sha256=sha256(path.read_bytes()).hexdigest())
    save(root/'contour_train.json',doc)
    save(root/'contour_progress.json',dict(images=position,rows=len(rows),done=True))
    print(counts,doc['data_sha256'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
