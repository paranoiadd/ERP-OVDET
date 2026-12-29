"""Prepare the pre-truncation Novel crop pool. The SQLite cache stores only image features."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np

try:
    from .admission_replay import (SETTINGS, check, digest, exported, load_sector, observations,
                                   predict, read)
    from .audit import save
    from .clip_cache import (IMAGES, forward, key, load_clip, load_rows, patch,
                             read_vec, rowset, stamp)
    from .prepare import DEFAULT
except ImportError:
    from admission_replay import (SETTINGS, check, digest, exported, load_sector, observations,
                                  predict, read)
    from audit import save
    from clip_cache import (IMAGES, forward, key, load_clip, load_rows, patch,
                            read_vec, rowset, stamp)
    from prepare import DEFAULT


def proof(root, job, expected):
    parent = 'ad_'+job+'_protected'
    info = read(root/parent/'done.json')
    m = read(root/job/'done.json')
    check(info['local_replay'] and info['job']['source']==job
          and info['proof']['sector_sha256']==expected
          and info['proof']['windows_sha256']==m['windows_sha256']
          and info['reference_sha256']==m['predictions_sha256']
          and info['predictions_sha256']==read(root/parent/'audit.json')['predictions_sha256']
          and not info.get('external_teacher',False),'different proposal generation')
    return dict(parent=parent, job=job, sector=expected, code=digest(
        {k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
         for k in ('clip_pool','student_prior','admission','admission_replay','sector_prior')}),
        protected_sha256=info['predictions_sha256'], inputs=info['proof'])


def pack(root, job, expected):
    folder = root/'clip_pool'
    folder.mkdir(exist_ok=True)
    source = proof(root,job,expected)
    images, novel, base, _ = load_rows(root, source['parent'])
    plan = {r['id']:r for r in read(root/'plan.json')['queue']}
    sector,_ = load_sector(root/'sector_prior.json','sector',expected)
    check(set(novel)==set(sector.novel),'wrong vocabulary')
    bank,_,_ = observations(root,job,plan,images,list(range(1,72)),sector)
    recovered,_ = predict(bank,sector.novel,SETTINGS['protected'])
    check(recovered==base and digest(recovered)==source['protected_sha256'],'different protected output')
    parts = []
    for i, w, h, count, _, ranked in bank:
        parts.append(np.column_stack((np.full(len(ranked),i),np.full(len(ranked),count),ranked)))
    points = np.concatenate(parts)
    path = folder/(job+'.npz')
    if not path.exists():
        with path.with_suffix('.partial').open('wb') as f:
            np.savez_compressed(f,pool=points)
        path.with_suffix('.partial').replace(path)
    with np.load(path,allow_pickle=False) as f:
        check(np.array_equal(points,f['pool']),'different candidate bank')
    selected = np.flatnonzero(np.isin(points[:,2],novel))
    record = dict(source=source, npz_sha256=sha256(path.read_bytes()).hexdigest(),
                  images=len(images), boxes=len(points), novel=len(selected),
                  protected=sum(r['category_id'] in novel for r in base))
    if path.with_suffix('.json').exists():
        check(read(path.with_suffix('.json'))==record,'different input signature')
    else:
        save(path.with_suffix('.json'),record)
    print(job,record['boxes'],record['novel'],record['protected'],flush=True)


def unpack(root, job, expected):
    folder = root/'clip_pool'
    info = read(folder/(job+'.json'))
    check(info['source']==proof(root,job,expected),'rerun pack on the original version')
    images,novel,base,_ = load_rows(root,info['source']['parent'])
    path = folder/(job+'.npz')
    check(info['npz_sha256']==sha256(path.read_bytes()).hexdigest(),'damaged pool')
    with np.load(path,allow_pickle=False) as f:
        pool = f['pool']
    check(pool.shape==(info['boxes'],8) and np.isfinite(pool).all(),'invalid detection pool')
    start = 0
    samples = []
    for im in images:
        i = im['id']
        stop = start
        while stop<len(pool) and pool[stop,0]==i:
            stop += 1
        group = pool[start:stop]
        n = min(len(group),100)
        check(np.all(group[:,1]==n),'unexpected count cutoff')
        boxes = group[:,2:]
        active = np.flatnonzero(np.isin(boxes[:,0],novel))
        samples.append((im,n,boxes,active,start+active))
        start = stop
    index = np.concatenate([r[-1] for r in samples])
    check(start==len(pool) and len(index)==info['novel'],'incomplete image alignment')
    return samples,index,info,base


def collect(root, job, expected, db, visual, identity, batch):
    begin = time.monotonic()
    folder = root/'clip_cache'
    samples,index,info,_ = unpack(root,job,expected)
    matrix,seen,pending,keys,crops = sha256(),[],set(),[],[]
    for step,(im,_,boxes,active,_) in enumerate(samples):
        if len(active)==0:
            continue
        i, w, h, name = (im[k] for k in ('id','width','height','file_name'))
        check(Path(name).name==name,'unexpected image path')
        raw = (IMAGES/name).read_bytes()
        imhash = sha256(raw).hexdigest()
        matrix.update(json.dumps([i,w,h,name,imhash]).encode())
        rgb = None
        for r in exported(i,boxes[active]):
            box = r['bbox']
            code = key(imhash,w,h,box,'tangent')
            seen.append(code)
            if code in pending or read_vec(db,code) is not None:
                continue
            if rgb is None:
                bgr = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                check(bgr is not None and bgr.shape==(h,w,3),'different image size')
                rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            crops.append(patch(rgb,box,'tangent'))
            keys.append(code)
            pending.add(code)
            if len(keys)==batch:
                forward(db,visual,crops,keys)
        if step%40==0:
            save(folder/'pool_progress.json',dict(job=job,images_read=step+1,new=len(pending)-len(keys),
                 rows=len(seen),total=len(index),seconds=time.monotonic()-begin))
    if keys:
        forward(db,visual,crops,keys)
    check(len(seen)==len(index),'unverified candidates')
    vectors = np.stack([read_vec(db,k) for k in seen])
    tag = 'pool_'+job
    meta = dict(identity,job=tag,kind='tangent',images_sha256=matrix.hexdigest(),
                parent_sha256=info['npz_sha256'],rows=len(seen),crops=len(set(seen)))
    features = rowset(folder,tag,'tangent',vectors,index,meta)
    check(np.array_equal(features,vectors),'changed cache contents')
    record = dict(job=job,images_read=len(samples),rows=len(index),new=len(pending),
                  total=len(index),seconds=time.monotonic()-begin)
    save(folder/'pool_progress.json',record)
    with (folder/'pool_timing.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(record)+'\n')
    print(record,flush=True)


def run(root,recipe,pack_only=False,jobs=None,threads=4,batch=32):
    cfg = read(recipe)
    check(jobs is None or set(jobs)<=set(cfg['jobs']),'unexpected detector')
    if pack_only:
        for job in jobs or cfg['jobs']:
            pack(root,job,cfg['sector'])
        return
    import torch
    check(1<=threads<=4 and 1<=batch<=64,'CPU or batch limit')
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    identity = stamp()
    code = sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    db = sqlite3.connect(root/'clip_cache'/('f_'+code+'.sqlite'))
    try:
        db.execute('CREATE TABLE IF NOT EXISTS crop(id BLOB PRIMARY KEY,vec BLOB,checksum BLOB)')
        visual = load_clip().visual
        for job in jobs or cfg['jobs']:
            collect(root,job,cfg['sector'],db,visual,identity,batch)
    finally:
        db.close()


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'visual_admission.json')
    cli.add_argument('--pack-only',action='store_true')
    cli.add_argument('--jobs',nargs='+')
    cli.add_argument('--threads',type=int,default=4)
    cli.add_argument('--batch',type=int,default=32)
    run(**vars(cli.parse_args()))
