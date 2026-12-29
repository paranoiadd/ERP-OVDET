"""Separate preparation of appearance descriptors and train-only scene classification."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

try:
    from .audit import V2, check, read, save
    from .edge_router import TABLE
    from .edge_scene import DOMAINS, classification
    from .fit_edge_scene import examples, classifier
    from .fit_quality import training_records
    from .fusion import IMAGES
    from .scene_style import PARAMS, TYPES, descriptor, features, load_model, normalize
except ImportError:
    from audit import V2, check, read, save
    from edge_router import TABLE
    from edge_scene import DOMAINS, classification
    from fit_edge_scene import examples, classifier
    from fit_quality import training_records
    from fusion import IMAGES
    from scene_style import PARAMS, TYPES, descriptor, features, load_model, normalize


def observations(root,split,images):
    check(split in ('train','val') and len(images)==(2865 if split=='train' else 1228),
          'unexpected partition')
    path = root/('style_'+split+'.npz')
    source = IMAGES.parent/split
    ids = np.array([r['id'] for r in images])
    code = sha256(Path(__file__).read_bytes()+Path(__file__).with_name('scene_style.py').read_bytes()+
                  cv2.__version__.encode()).hexdigest()
    identity = sha256()
    cache = None
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            check(f['code'].item()==code and np.array_equal(f['ids'],ids),'incompatible descriptor cache')
            cache,signature = f['values'],f['images'].item()
    cv2.setNumThreads(1)
    packed = []
    for i,item in enumerate(images):
        name = item['file_name']
        check(name==Path(name).name,'unexpected filename')
        buf = (source/name).read_bytes()
        identity.update(sha256(buf).digest())
        if cache is None:
            bgr = cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            check(bgr is not None and bgr.shape[:2]==(item['height'],item['width']),'bad image')
            packed.append(descriptor(bgr))
    if cache is None:
        cache = np.stack(packed)
        signature = identity.hexdigest()
        with path.with_suffix('.partial').open('wb') as f:
            np.savez_compressed(f,values=cache,images=signature,ids=ids,code=code)
        path.with_suffix('.partial').replace(path)
    check(identity.hexdigest()==signature and cache.shape==(len(images),6,17)
          and np.isfinite(cache).all(),'changed inputs')
    return cache,sha256(path.read_bytes()).hexdigest()


def fit(z,labels):
    values,mu,sd = normalize(z)
    coef = classifier(values,labels)
    return dict(weights=coef.tolist(),center=mu.tolist(),scale=sd.tolist())


def classify(x,params):
    z,_,_ = normalize(x,np.asarray(params['center']),np.asarray(params['scale']))
    return classification(z,np.array(params['weights']))


def run(root,prepare_validation=False):
    cv2.setNumThreads(1)
    if prepare_validation:
        images = read(V2/'annotations/val_full.json')['images']
        _,sha = observations(root,'val',images)
        print(len(images),sha)
        return
    _,_,truth = training_records()
    images = read(V2/'annotations/train_base.json')['images']
    eligible = np.array([bool(truth[im['id']]) for im in images])
    bands,signature = observations(root,'train',images)
    check(sha256((root/'edge_scene.json').read_bytes()).hexdigest()==TABLE,'unexpected specialist bank')
    base,novel,index,data = examples(root)
    check(eligible.sum()==len(index)==2731,'different training observations')
    groups,held = index[:,0],index[:,1].astype(bool)
    doc = dict(train=signature,parent=TABLE,base=base,novel=novel,params=PARAMS,holdout={},models={},
               code={n+'.py':sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                     for n in ('scene_style','fit_scene_style','fit_edge_scene','edge_scene')})
    for k,(cues,*_) in data.items():
        for mode in TYPES:
            tag = k+'_'+mode if mode=='joint' else mode
            if tag in doc['models']:
                continue
            x = features(bands[eligible],cues,mode)
            scores = classify(x[held],fit(x[~held],groups[~held]))
            target = groups[held]
            good = scores.argmax(1)==target
            doc['holdout'][tag] = dict(images=len(target),correct=int(good.sum()),
                loss=float(-np.log(scores[np.arange(len(target)),target].clip(1.e-12,None)).mean()),
                per_source={name:int(good[target==j].sum()) for j,name in enumerate(DOMAINS)})
            print(tag,doc['holdout'][tag],flush=True)
            doc['models'][tag] = fit(x,groups)
    raw = (json.dumps(doc,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    path = root/'scene_style.json'
    if path.exists():
        check(path.read_bytes()==raw,'changed appearance model')
    else:
        save(path,raw)
    sha = sha256(raw).hexdigest()
    load_model(path,sha)
    print(sha)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--prepare-validation',action='store_true')
    run(**vars(cli.parse_args()))
