"""Replay the real training region selector at a fixed scale with the detector environment."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import torch
from mmengine.config import Config
from mmdet.utils import register_all_modules

from ovdet.methods.baron.erp_pseudo_kd import ErpPseudoBoxBank
from ovdet.methods.baron.erp_regions import select_regions


ROOT=Path(__file__).resolve().parents[2]


def run(source,cfg):
    train=Path(cfg.model.roi_head.ovd_cfg.baron_kd.boxes_cache.json_path)
    data=json.loads(train.read_bytes())
    human=defaultdict(list)
    for a in data['annotations']:
        if not a.get('iscrowd'):
            x,y,w,h=a['bbox']
            human[a['image_id']].append([x,y,x+w,y+h])
    bank=ErpPseudoBoxBank(source,train,score_thr=0.,labeled=True)
    enabled=torch.tensor([k+1 in cfg.novel_ids for k in range(len(bank.classes))])
    counts=Counter()
    cats=Counter()
    for k,(name,h,w) in bank.images.items():
        if not human[k]:
            continue
        f=min(1333/w,800/h)
        H,W=int(h*f+.5),int(w*f+.5)
        meta=dict(img_id=k,img_path=name,ori_shape=(h,w),img_shape=(H,W),
                  flip=False,scale_factor=(W/w,H/h))
        gt=torch.tensor(human[k],dtype=torch.float32)*torch.tensor([W/w,H/h,W/w,H/h])
        rows=bank.regions_for_sample(meta,gt)
        valid=rows[enabled[rows.labels]]
        selected,protected=select_regions(valid,gt,(H,W),**cfg.model.selection)
        counts.update(images=1,selected=len(selected),guard=len(protected),covered=int(len(selected)>0))
        short=(selected.bboxes[:,2:]-selected.bboxes[:,:2]).amin(dim=1)
        for t in (8,16,32):
            keep=short<t
            counts['lt'+str(t)]+=int(keep.sum())
            counts['images_lt'+str(t)]+=int(keep.any())
        for label in selected.labels[short<16].tolist():
            cats[bank.classes[label]]+=1
    return dict(sha256=sha256(source.read_bytes()).hexdigest(),counts=dict(counts),lt16_categories=dict(cats))


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--teacher',default='teacher')
    args=ap.parse_args()
    torch.set_num_threads(1)
    register_all_modules()
    cfg=Config.fromfile(str(ROOT/'configs/baron/ov_erp/transfer/world_full.py'))
    results={'original':run(Path(cfg.model.world_file),cfg)}
    more=args.root/args.teacher/'teacher.json'
    if more.is_file():
        results['augmented']=run(more,cfg)
        assert results['augmented']['sha256']==json.loads((more.parent/'done.json').read_bytes())['teacher_sha256']
    name=args.root/('teacher_selection_micro.json' if args.teacher=='micro' else 'teacher_selection.json')
    name.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print({k:v['counts'] for k,v in results.items()})
