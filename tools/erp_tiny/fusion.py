"""Fuse final boxes without labels from any evaluation image. Input coordinates are original pixels."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np

try:
    from .geometry import canonical_short
except ImportError:
    from geometry import canonical_short

ROOT=Path(__file__).resolve().parents[2]
IMAGES=ROOT/'data/four_datasets_merge/releases/v1/images/val'
PREVIOUS=ROOT/'work_dirs/erp_transfer_gpu3_20261218_1000/standard'
EXPERT=ROOT/'work_dirs/erp_eval_cache/world_v2_predictions.json'


def by_image(rows):
    result=defaultdict(list)
    for d in rows:
        x,y,w,h=d['bbox']
        if min(w,h)<=0:
            continue
        result[d['image_id']].append([d['category_id'],d['score'],x,y,x+w,y+h])
    return {k:np.asarray(v,dtype=np.float64) for k,v in result.items()}


def intersection(a,b):
    w=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    xy=w.prod(2)
    return xy/np.maximum(1e-8,np.prod(a[:,2:]-a[:,:2],axis=1)[:,None]+np.prod(b[:,2:]-b[:,:2],axis=1)[None]-xy)


def nms(rows,max_count=100,threshold=.50):
    if len(rows)==0:
        return np.empty((0,6))
    active=np.where((rows[:,1]>.01)&(rows[:,1]<=1)&np.isfinite(rows).all(1)&
                    (rows[:,4:]>rows[:,2:4]).all(1))[0]
    if not len(active):
        return rows[:0]
    a=rows[active[np.argsort(-rows[active,1],kind='stable')]]
    keep=np.ones(len(a),bool)
    for k in np.unique(a[:,0]):
        ix=np.flatnonzero(a[:,0]==k)
        if len(ix)>1:
            conflict=intersection(a[ix,2:],a[ix,2:])>threshold
            for i,j in enumerate(ix):
                if keep[j]:
                    keep[ix[i+1:][conflict[i,i+1:]]]=False
    return a[keep][:max_count]


def merge(coarse,detail,w,h,policy='tiny'):
    """All methods use the same 0.50 classwise NMS and a shared top 100 budget."""
    if policy=='union':
        return nms(np.concatenate([coarse,detail]))
    if policy=='detail':
        return nms(detail)
    if policy not in ('tiny','support','soft','expert'):
        raise KeyError(policy)
    if not len(detail):
        return coarse
    small=detail.copy()
    size=canonical_short(small[:,2:],w,h)
    # Bidirectional scale prior. At normal scale the global detector already covers
    # most large objects. Keep global scores intact outside the ambiguous interval.
    quality=np.clip((56-size)/32,0,1)
    if policy=='soft':
        quality=.4+.6*quality
    if policy=='expert':
        quality*=.70
    small[:,1]*=quality
    if policy in ('support','expert') and len(coarse):
        # Agreement raises the score of the more reliable box. Matching is class-aware.
        pairs=intersection(small[:,2:],coarse[:,2:])
        affinity=(pairs>=.5)&(small[:,None,0]==coarse[None,:,0])
        combined=affinity*coarse[None,:,1]
        agree=combined.max(1)
        score=small[:,1]
        small[:,1]=np.where((score>=agree)&(agree>0),score+.35*(1-score)*agree,score)
        backup=coarse.copy()
        extra=(affinity*score[:,None]).max(0)
        backup[:,1]+=np.where(backup[:,1]>extra,.35*(1-backup[:,1])*extra,0)
        coarse=backup
    return nms(np.concatenate([coarse,small]))


def coco_rows(image_id,boxes):
    return [dict(image_id=image_id,category_id=int(c),score=float(s),
                 bbox=[float(x),float(y),float(u-x),float(v-y)]) for c,s,x,y,u,v in boxes]


def read(filename):
    return json.loads(filename.read_bytes())


def load_source(base,source,images):
    if source=='reference':
        p,=PREVIOUS.glob('runs/_eval/world_full/seed_3407/plain/*/detections.bbox.json')
        expected=read(PREVIOUS/'paired.json')['final_predictions']
    elif source=='expert':
        raw=EXPERT.read_bytes()
        digest=sha256(raw).hexdigest()
        if digest!='d07c754448ee75ca0284f0ec0a26dcc8d14b3663bdbcba1d74f9fcfb87599327':
            raise ValueError('teacher cache')
        record=json.loads(raw)
        if record['info']['role']!='inference_only':
            raise ValueError('no training caches at test')
        rows=[]
        for img in images:
            data=record['predictions'][img['file_name']]
            if data['shape']!=[img['height'],img['width']]:
                raise ValueError('image shape')
            rows.extend(dict(r,image_id=img['id']) for r in data['detections'])
        return {k:nms(v) for k,v in by_image(rows).items()},digest
    else:
        p=base/source/'predictions.bbox.json'
        expected=read(base/source/'done.json')['predictions_sha256']
    raw=p.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError('cache does not match its input run')
    return by_image(json.loads(raw)),expected


def replay(base,name,main,detail,policy):
    # Only the image manifest is needed. No class frequencies or ground truth are used to rank boxes.
    images=read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    coarse,h1=load_source(base,main,images)
    fine,h2=load_source(base,detail,images)
    settings=dict(coarse=main,detail=detail,policy=policy,coarse_sha256=h1,detail_sha256=h2,
                  fusion_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    folder=base/name
    if folder.exists():
        if (folder/'done.json').exists() and read(folder/'done.json')['job']==settings:
            return
        raise FileExistsError('choose a new output key')
    start=time.perf_counter()
    out=[]
    empty=np.empty((0,6))
    for im in images:
        a=coarse.get(im['id'],empty)
        b=fine.get(im['id'],empty)
        detections=merge(a,b,im['width'],im['height'],policy)
        out.extend(coco_rows(im['id'],detections))
    elapsed=time.perf_counter()-start
    raw=json.dumps(out,separators=(',',':'),allow_nan=False).encode()
    meta=dict(job=settings,external_teacher=(detail=='expert' or main=='expert'),
              predictions_sha256=sha256(raw).hexdigest(),boxes=len(out),merge_cpu_s=elapsed)
    folder.mkdir()
    (folder/'predictions.bbox.json').write_bytes(raw)
    (folder/'done.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    print(name,len(out),'merged in',round(elapsed,2),'s')


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('directory',type=Path)
    cli.add_argument('name')
    cli.add_argument('main')
    cli.add_argument('detail')
    cli.add_argument('policy',choices=('union','tiny','support','detail','soft','expert'))
    options=cli.parse_args()
    if not all(n.replace('_','').isalnum() for n in (options.name,options.main,options.detail)):
        cli.error('invalid run key')
    replay(options.directory,options.name,options.main,options.detail,options.policy)
