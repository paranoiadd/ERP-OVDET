"""CPU-only CLIP cache over detector boxes. Never consumes evaluation annotations."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import time

import cv2
import numpy as np

try:
    from .audit import V2, check, read, save
    from .clip_patch import KINDS, WEIGHTS, checked_file, encode, load_clip, patch
    from .fit_quality import RULES_SHA
    from .fusion import IMAGES
except ImportError:
    from audit import V2, check, read, save
    from clip_patch import KINDS, WEIGHTS, checked_file, encode, load_clip, patch
    from fit_quality import RULES_SHA
    from fusion import IMAGES


VAL = '839f4e9f30ce57bff57a83fd89fb6bc21d49cb01dec7baa67039a72fd884071b'


def load_rows(root,name):
    check(re.fullmatch('[a-z][a-z0-9_]{1,44}',name),'invalid detector id')
    data = (root/name/'predictions.bbox.json').read_bytes()
    sha = sha256(data).hexdigest()
    check(sha==read(root/name/'done.json')['predictions_sha256']==read(root/name/'audit.json')['predictions_sha256'],
          'unverified CLIP input')
    rules = V2/'manifests/split_rules.json'
    val = V2/'annotations/val_full.json'
    checked_file(rules,RULES_SHA)
    checked_file(val,VAL)
    images = read(val)['images']
    novel = sorted(set(k for cats in read(rules)['cohorts'].values() for k in cats))
    check(len(novel)==18 and len(images)==1228,'wrong split')
    return images,novel,json.loads(data),sha


def stamp():
    import torch
    return dict(clip_sha256=WEIGHTS,torch=str(torch.__version__),opencv=cv2.__version__,
                numpy=np.__version__,rules_sha256=RULES_SHA,
                patch_sha256=sha256(Path(__file__).with_name('clip_patch.py').read_bytes()).hexdigest(),
                cache_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def key(imhash,w,h,box,kind):
    x,y,bw,bh = box
    # Non-ERP and very wide fallback crops are exactly identical to flat.
    lat = np.pi*(.5-(y+.5*bh)/h)
    if kind=='tangent' and (w!=2*h or 1.5*max(bh,bw*np.cos(lat))>h/2. or bw>w/4.):
        kind = 'flat'
    return sha256(json.dumps([imhash,w,h,kind,*box],allow_nan=False).encode()).digest()


def read_vec(db,k):
    row = db.execute('SELECT vec,checksum FROM crop WHERE id=?',(k,)).fetchone()
    if row is None:
        return
    raw,checksum = row
    check(len(raw)==2048 and sha256(k+raw).digest()==checksum,'damaged local CLIP feature')
    return np.frombuffer(raw,dtype='<f4')


def forward(db,visual,crops,keys):
    features = encode(visual,crops)
    with db:
        for k,v in zip(keys,features):
            raw = v.astype('<f4').tobytes()
            db.execute('INSERT INTO crop VALUES (?,?,?)',(k,raw,sha256(k+raw).digest()))
    crops.clear()
    keys.clear()


def rowset(folder,name,kind,source,index,meta):
    path = folder/(name+'.'+kind+'.npz')
    info = path.with_suffix('.json')
    if path.is_file() and info.is_file():
        check(read(info)['inputs']==meta and read(info)['npz_sha256']==sha256(path.read_bytes()).hexdigest(),
              'inconsistent CLIP data')
        with np.load(path,allow_pickle=False) as f:
            ix,features = f['index'],f['vectors']
        check(np.array_equal(ix,index) and features.shape==(len(ix),512) and
              np.allclose(np.linalg.norm(features,axis=1),1.,atol=2.e-6),'invalid CLIP feature matrix')
        return features
    if source is None:
        raise ValueError('missing CLIP output '+name+' '+kind)
    target = path.with_suffix('.partial')
    with target.open('wb') as f:
        np.savez(f,index=index,vectors=source)
    target.replace(path)
    save(info,dict(inputs=meta,npz_sha256=sha256(path.read_bytes()).hexdigest()))
    return rowset(folder,name,kind,None,index,meta)


def selected(rows,novel):
    return np.array([j for j,r in enumerate(rows) if r['category_id'] in novel],np.int64)


def collect(db,visual,folder,identity,job,kind,batch):
    begin = time.monotonic()
    images,novel,rows,digest = load_rows(folder.parent,job)
    index = selected(rows,novel)
    groups = defaultdict(list)
    for j in index:
        groups[rows[j]['image_id']].append(j)
    pending,keys,crops = set(),[],[]
    seen,unique = {},set()
    matrix = sha256()
    for n,im in enumerate(images):
        i,w,h = im['id'],im['width'],im['height']
        if i not in groups:
            continue
        name = im['file_name']
        check(Path(name).name==name,'unexpected filename')
        data = (IMAGES/name).read_bytes()
        imhash = sha256(data).hexdigest()
        matrix.update(json.dumps([i,w,h,name,imhash]).encode())
        rgb = None
        for j in groups[i]:
            box = rows[j]['bbox']
            k = key(imhash,w,h,box,kind)
            seen[j] = k
            unique.add(k)
            if k in pending or read_vec(db,k) is not None:
                continue
            if rgb is None:
                bgr = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                check(bgr is not None and bgr.shape==(h,w,3),'image dimensions changed')
                rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            crops.append(patch(rgb,box,kind))
            keys.append(k)
            pending.add(k)
            if len(crops)==batch:
                forward(db,visual,crops,keys)
        if n%40==0:
            save(folder/'progress.json',dict(job=job,kind=kind,images_read=n+1,rows=len(seen),
                 new=len(pending)-len(crops),total=len(index),seconds=time.monotonic()-begin))
    if crops:
        forward(db,visual,crops,keys)
    check(len(seen)==len(index) and seen,'wrong CLIP row count')
    features = np.stack([read_vec(db,seen[j]) for j in index])
    meta = dict(identity,job=job,kind=kind,images_sha256=matrix.hexdigest(),parent_sha256=digest,
                rows=len(seen),crops=len(unique),novel=novel)
    actual = rowset(folder,job,kind,features,index,meta)
    check(np.array_equal(features,actual),'feature drift')
    record = dict(job=job,kind=kind,images_read=len(images),rows=len(seen),new=len(pending),
                  total=len(index),seconds=time.monotonic()-begin)
    save(folder/'progress.json',record)
    history = folder/'timing.jsonl'
    with history.open('a',encoding='utf8') as h:
        h.write(json.dumps(record)+'\n')
    print(record,flush=True)


def fetch(root,job,kind,index,digest):
    folder = root/'clip_cache'
    info = read(folder/(job+'.'+kind+'.json'))['inputs']
    check(all(info[k]==v for k,v in stamp().items()) and info['parent_sha256']==digest and
          info['kind']==kind and info['job']==job and len(index)==info['rows'],'CLIP cache mismatch')
    return rowset(folder,job,kind,None,index,info)


def run(root,jobs,kinds,threads=4,batch=24):
    import torch
    check(1<=threads<=4 and 1<=batch<=64,'CPU or batch limit')
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    identity = stamp()
    folder = root/'clip_cache'
    folder.mkdir(exist_ok=True)
    code = sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    db = sqlite3.connect(folder/('f_'+code+'.sqlite'))
    try:
        db.execute('CREATE TABLE IF NOT EXISTS crop(id BLOB PRIMARY KEY,vec BLOB,checksum BLOB)')
        visual = load_clip().visual
        for kind in kinds:
            for name in jobs:
                collect(db,visual,folder,identity,name,kind,batch)
    finally:
        db.close()


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--jobs',nargs='+',required=True)
    cli.add_argument('--kinds',nargs='+',choices=KINDS,default=['tangent','flat','erased'])
    cli.add_argument('--threads',type=int,default=4)
    cli.add_argument('--batch',type=int,default=24)
    run(**vars(cli.parse_args()))
