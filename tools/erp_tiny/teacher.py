"""Increase train-only tiny pseudo-label coverage from an equatorial detail pass."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from geometry import windows, canonical_short
from worker import load,dump,stamp
from tools.build_erp_world_teacher import build_teacher, fuse_views, PROMPTS, RELEASES, TRAIN, ROOT
from tools.audit_erp_world import xywh_iou, audit

BASE=ROOT/'data/metadata/erp_v2_world_train.json'
CFG='configs/pretrain/yolo_world_v2_x_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py'
HASH='e1a4d95c204c937b0529f4da6a4fa534c1b9a0a2c7eef8fba58af19c5fdb3513'
CLIP_HASH='a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f'


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<22),b''):
            h.update(block)
    return h.hexdigest()


def setup(output,device):
    repo=ROOT.parent/'YOLO-World'
    overlay=output/'teacher_libs'
    if overlay.is_dir():
        sys.path.insert(0,str(overlay))
    old=load(BASE)
    info=old['info']
    train=load(TRAIN)
    if (digest(TRAIN)!=info['train_sha256'] or old['images']!=train['images'] or old['categories']!=train['categories']):
        raise ValueError('training split or vocabulary')
    cfg=repo/CFG
    # The original Windows teacher and the Linux checkout specify different
    # paths to the same local text model. Validate everything except that path.
    normalized=b'\n'.join(x for x in cfg.read_bytes().replace(b'\r\n',b'\n').splitlines()
                          if not x.strip().startswith(b'text_model_name ='))
    if hashlib.sha256(normalized).hexdigest()!=HASH:
        raise ValueError('unrecognized teacher config')
    args=SimpleNamespace(repo=repo,config=cfg,text_model=repo/'openai/clip-vit-base-patch32-projection',
                         checkpoint=repo/'weights'/info['checkpoint'],device=device,size=1280,score=.10)
    if digest(args.checkpoint)!=info['checkpoint_sha256'] or digest(args.text_model/'pytorch_model.bin')!=CLIP_HASH:
        raise ValueError('teacher checkpoint mismatch')
    if not all(digest(args.text_model/p)==expected for p,expected in info['tokenizer'].items()):
        raise ValueError('text model mismatch')
    names=[PROMPTS.get(cat['name'],cat['name']) for cat in train['categories']]
    if names!=info['prompts'] or info['size']!=1280 or info['score_min']!=.10:
        raise ValueError('prompt or threshold changed')
    model,pipe=build_teacher(args,names)
    return old,train,model,pipe


@torch.no_grad()
def detail(model,pipe,image,n_classes):
    h,w=image.shape[:2]
    groups=defaultdict(list)
    for idx,v in enumerate(windows(w,h,3,band=.45)):
        sample=pipe(dict(img=v.extract(image),img_id=0))
        pred=model.test_step(dict(inputs=[sample['inputs']],data_samples=[sample['data_samples']]))[0].pred_instances.cpu()
        xyxy,keep=v.restore(pred.bboxes.numpy(),margin=1.5)
        short=canonical_short(xyxy,w,h)
        scores=pred.scores.numpy()
        labels=pred.labels.numpy()
        keep&=(short>=2)&(short<40)&(labels>=0)&(labels<n_classes)&(scores>=.10)
        for j in np.flatnonzero(keep):
            groups[int(labels[j])+1].append((xyxy[j].astype(np.float64),float(scores[j]),'band'+str(idx)))
    return [dict(category_id=k,**item) for k,source in groups.items() for item in fuse_views(source)]


def add_views(image_id,initial,candidates):
    """Keep each accepted original target intact. New evidence can promote a weak one."""
    merged=[dict(r) for r in initial]
    for box in sorted(candidates,key=lambda r:-r['score']):
        best=max([(xywh_iou(r['bbox'],box['bbox']),i) for i,r in enumerate(merged)
                  if r['category_id']==box['category_id']],default=(0,-1))
        if best[0]>=.50:
            original=merged[best[1]]
            if original['score']>=(.18 if len(set(original['views']))>=2 else .35):
                continue
            combined=sorted(set(original['views'])|set(box['views']))
            if max(original['score'],box['score'])>=.18:
                merged[best[1]]=dict(box,image_id=image_id,score=max(original['score'],box['score']),views=combined)
        elif box['score']>=.35 or (box['score']>=.24 and len(set(box['views']))>=2):
            merged.append(dict(box,image_id=image_id))
    return merged


def build(folder,job):
    cv2.setNumThreads(1)
    t=time.monotonic()
    old,train,model,pipe=setup(folder.parent,'cuda:0')
    n=len(train['images'])
    if n!=2865 or len(set(r['id'] for r in train['images']))!=n:
        raise ValueError('training image split size')
    source=defaultdict(list)
    for r in old['annotations']:
        source[r['image_id']].append(r)
    rows=[]
    candidates=0
    for i,item in enumerate(train['images'],1):
        path=RELEASES/'v1/images/train'/item['file_name']
        image=cv2.imread(str(path))
        if image is None or image.shape[:2]!=(item['height'],item['width']):
            raise ValueError('image mismatch')
        extra=detail(model,pipe,image,len(train['categories']))
        merged=add_views(item['id'],source[item['id']],extra)
        candidates+=len(extra)
        rows.extend(merged)
        if i==1 or i%50==0 or i==n:
            data=dict(stamp=stamp(),step=i,phase='teacher',images=n,boxes=len(rows),
                     proposals=candidates,elapsed=round(time.monotonic()-t,2))
            dump(folder/'progress.json',data)
            print(data,flush=True)
    info=dict(old['info'],counts=dict(Counter(a['category_id'] for a in rows)),role='training_only',
              additional_views='4 longitude windows, width 1/3, height 0.45, only strict 2:1 wraps',
              source_sha256=digest(BASE),detail_script_sha256=digest(Path(__file__)),teacher_config_canonical=HASH,
              text_model_sha256=CLIP_HASH)
    target=folder/'teacher.json'
    tmp=target.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(info=info,images=train['images'],categories=train['categories'],annotations=rows),
                              ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf8')
    tmp.replace(target)
    result=dict(job=job,input_sha256=info['checkpoint_sha256'],teacher_sha256=digest(target),
                images=n,boxes=len(rows),candidates=candidates,runtime=round(time.monotonic()-t,3),
                peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    dump(folder/'done.json',result)
    print('TRAINING EXPORT',result,flush=True)
