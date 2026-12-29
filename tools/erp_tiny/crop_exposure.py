"""Training-only CPU diagnostic for the crossed crop ablation, independent of model outputs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config
from mmdet.utils import register_all_modules

from crop import ErpSmallWindow, project_teacher
from crop_sources import ORIGINAL, SOURCES
from geometry import canonical_short
from ovdet.methods.baron.erp_pseudo_kd import ErpPseudoBoxBank
from ovdet.methods.baron.erp_regions import select_regions

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (3407,3408,3409)


def diagnostic(bank, meta, gt, allowed, selection):
    if meta['erp_window']:
        regions = project_teacher(bank,meta,gt.device,gt.dtype)
    else:
        regions = bank.regions_for_sample(meta,gt)
    targets,guard = select_regions(regions[allowed[regions.labels]],gt,meta['img_shape'],**selection)
    sides = targets.bboxes[:,2:]-targets.bboxes[:,:2]
    short = sides.amin(1)
    ori_h,ori_w = meta['ori_shape']
    # This is the visible extent expressed at native sampling, after edge clipping.
    visible = (sides/sides.new_tensor(meta['scale_factor'])).amin(1)*min(1333/ori_w,800/ori_h)
    tiny = visible<16
    large_enough = tiny & (short>=16)
    return dict(selected=len(targets), guard=len(guard), positive=int(len(targets)>0),
                tiny=int(tiny.sum()), tiny_present=int(tiny.any()),
                enlarged=int(large_enough.sum()), enlarged_present=int(large_enough.any()))


def replay(image, boxes, aug, seed):
    h,w = image['height'],image['width']
    # Only the pixel array shape is read by the selector and the coordinate transform.
    # No detector sees this dummy input. The public transform still performs its actual crop.
    sample = dict(img_id=image['id'],ori_shape=(h,w),img_shape=(h,w),
                  img=np.broadcast_to(np.zeros(1,np.uint8),(h,w,1)),
                  gt_bboxes=boxes.copy(),gt_bboxes_labels=np.zeros(len(boxes),np.int64))
    np.random.seed(np.random.SeedSequence([seed,image['id']]).generate_state(1)[0])
    result = aug.transform(sample)
    rh,rw = result['img_shape'][:2]
    s = min(1333/rw,800/rh)
    height,width = int(rh*s+.5),int(rw*s+.5)
    scale = width/rw,height/rh
    gt = torch.as_tensor(result['gt_bboxes'],dtype=torch.float32)*torch.tensor(scale*2)
    meta = dict(img_id=image['id'],img_path=image['file_name'],ori_shape=(h,w),
                img_shape=(height,width),flip=False,scale_factor=scale,
                erp_window=result['erp_window'])
    return meta,gt


def run(base):
    cfg = Config.fromfile(str(ROOT/'configs/baron/ov_erp/transfer/world_full.py'))
    path = Path(cfg.model.roi_head.ovd_cfg.baron_kd.boxes_cache.json_path)
    data = json.loads(path.read_bytes())
    assert path.name=='train_base.json' and len(data['images'])==2865
    old = Path(cfg.model.world_file)
    dense = base/'teacher/teacher.json'
    files = dict(original=old,dense=dense)
    hashes = {tag:sha256(p.read_bytes()).hexdigest() for tag,p in files.items()}
    assert hashes['original']==ORIGINAL and hashes['dense']==json.loads((dense.parent/'done.json').read_bytes())['teacher_sha256']
    assert json.loads(dense.read_bytes())['info']['source_sha256']==ORIGINAL
    human = defaultdict(list)
    for a in data['annotations']:
        if not a.get('iscrowd') and not a.get('ignore'):
            x,y,w,h = a['bbox']
            if a['area']>0 and min(w,h)>=1:
                human[a['image_id']].append([x,y,x+w,y+h])
    banks = {k:ErpPseudoBoxBank(p,path,0.,labeled=True) for k,p in files.items()}
    allowed = torch.tensor([i+1 in cfg.novel_ids for i in range(len(banks['original'].classes))])
    windows = {k:ErpSmallWindow(p,cfg.novel_ids,prob=1.,cyclic=True,region='focus') for k,p in files.items()}
    pools = {k:Counter() for k in files}
    by_seed = {seed:{k:Counter() for k in SOURCES} for seed in SEEDS}
    same = Counter()
    for im in data['images']:
        key = im['id']
        if not human[key] or min(im['width'],im['height'])<32:
            continue
        boxes = np.array(human[key],np.float32)
        for name,aug in windows.items():
            candidates = aug.teacher.get(key,np.empty((0,4),np.float32))
            small = canonical_short(candidates,im['width'],im['height'])<32
            base_small = canonical_short(boxes,im['width'],im['height'])<32
            pools[name].update(images=1, novel=int(small.any()), candidates=int(small.sum()),
                               fallback=int(not small.any() and base_small.any()),
                               no_anchor=int(not small.any() and not base_small.any()))
        for seed in SEEDS:
            seen = []
            for name,aug in windows.items():
                meta,gt = replay(im,boxes,aug,seed)
                window = meta['erp_window']
                seen.append(window)
                for arm,(targets,selector) in SOURCES.items():
                    if selector!=name:
                        continue
                    dst = by_seed[seed][arm]
                    result = diagnostic(banks[targets],meta,gt,allowed,cfg.model.selection)
                    dst.update(images=1,crops=int(bool(window)),wrap=int(bool(window) and
                               (window[0]<0 or window[0]+window[2]>im['width'])))
                    dst.update(result)
                    if window:
                        dst.update(crops_without_targets=int(not result['positive']))
            same.update(total=1,same=int(seen[0]==seen[1]),both=int(all(seen)),
                        same_active=int(bool(seen[0]) and seen[0]==seen[1]))
    totals = {arm:sum((r[arm] for r in by_seed.values()),Counter()) for arm in SOURCES}
    for k,v in totals.items():
        assert v['images']==len(SEEDS)*pools['original']['images'] and v['enlarged']<=v['tiny']<=v['selected']
    for a,b in (('focus','dense_target_only'),('dense_window_only','dense_focus')):
        assert totals[a]['crops']==totals[b]['crops'] and totals[a]['wrap']==totals[b]['wrap']
    return dict(train_sha256=sha256(path.read_bytes()).hexdigest(),teacher_sha256=hashes,
                resize=[1333,800],prob=1.,seeds=SEEDS,pools=pools,same_window=same,
                counts=totals,by_seed=by_seed,
                code={k:sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
                      for k in ('crop_exposure.py','crop.py','geometry.py','crop_sources.py')})


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    register_all_modules()
    report = run(args.base)
    output = args.base/'crop_exposure.json'
    body = json.dumps(report,indent=2,ensure_ascii=False)+'\n'
    if output.exists():
        if output.read_text(encoding='utf8')!=body:
            raise ValueError('previous diagnostic differs')
    else:
        with output.open('x',encoding='utf8') as handle:
            handle.write(body)
    print(sha256(output.read_bytes()).hexdigest(), 'verified', report['same_window'])
