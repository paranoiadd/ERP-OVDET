"""Audit lost spatial support across actual uncalibrated detector outputs. Evaluation only."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from .scale_complement_replay import (DEFAULT, EMPTY, PROFILES, by_image, check, complementary, extra_views,
        native_key, predictions, read, specs, split_views, table, windows)
    from .small_crossings import annotation, masks, sources
    from .fusion import intersection
except ImportError:
    from scale_complement_replay import (DEFAULT, EMPTY, PROFILES, by_image, check, complementary, extra_views,
        native_key, predictions, read, specs, split_views, table, windows)
    from small_crossings import annotation, masks, sources
    from fusion import intersection


def overlaps(boxes,labels,detections):
    iou = intersection(boxes,detections[:,2:])
    best = iou.max(axis=1,initial=0.)
    same = np.where(labels[:,None]==detections[None,:,0],iou,0.).max(axis=1,initial=0.)
    return np.stack((best,same),axis=1)


def partition(absent,core,extra):
    spatial,correct = core.T
    expanded,alternative = extra.T
    available = spatial>=.25
    only_extra = ~available&(expanded>=.25)
    missing = ~available&~only_extra
    parts = dict(raw_same50=absent&(correct>=.5),raw_same25=absent&(correct>=.25)&(correct<.5),
                 raw_other=absent&available&(correct<.25),
                 extra_same50=absent&only_extra&(alternative>=.5),
                 extra_same25=absent&only_extra&(alternative>=.25)&(alternative<.5),
                 extra_other=absent&only_extra&(alternative<.25),no_raw25=absent&missing)
    check(np.array_equal(np.sum(list(parts.values()),axis=0),absent.astype(int)),'unclassified error')
    return parts


def run(root,recipe):
    cfg = read(recipe)
    gt = annotation('novel')
    ids,groups = masks(gt,sources(gt))
    images = read(root/'panorama_images.json')
    check({r['id']:r for r in images}==gt.imgs,'different image metadata')
    labels,coords = [],[]
    locations = defaultdict(list)
    for j,k in enumerate(ids):
        item = gt.anns[int(k)]
        locations[item['image_id']].append(j)
        labels.append(item['category_id'])
        x,y,w,h = item['bbox']
        coords.append([x,y,x+w,y+h])
    coords,labels = np.array(coords),np.array(labels)
    teacher = by_image(predictions(root,'x_teacher'))
    categories = list(range(1,72))
    results = []
    for family in ('rb_context','rb_tight'):
        for seed in (3407,3408,3409):
            key = family+('' if seed==3407 else '_'+str(seed))
            spec = cfg['jobs'][key]
            meta = {k:read(root/s/'done.json') for k,s in spec.items()}
            budget = meta['budget']
            native = native_key(budget['job']['source'])
            wide = by_image(predictions(root,native))
            checkpoint = read(root/native/'done.json')['input_sha256']
            check(all(x['input_sha256']==checkpoint and x['job']['seed']==seed for x in meta.values()),
                  'different student views')
            shapes = specs(images,PROFILES[budget['job']['profile']])
            layout = {str(i):[slot.geometry for slot in slots] for i,slots in shapes.items()}
            active = split_views(windows(root/spec['budget'],budget,layout),shapes,categories)
            extras = extra_views(root,images,meta['medium'],meta['zoom'],categories)
            final = {'budget':spec['head'],'full':'sc_'+key+'_boxes','paired':'td_'+key+'_confident'}
            stored = {k:by_image(predictions(root,v)) for k,v in final.items()}
            all_cases = ('native','views','extra','teacher',*stored)
            measures = {k:np.zeros((len(ids),2)) for k in all_cases}
            for i,j in locations.items():
                w,h = gt.imgs[i]['width'],gt.imgs[i]['height']
                ext,_ = complementary(extras,i,w,h)
                batches = dict(native=wide.get(i,EMPTY),views=np.concatenate([s.get(i,EMPTY) for s in active]),
                               extra=ext,teacher=teacher.get(i,EMPTY),**{k:t.get(i,EMPTY)for k,t in stored.items()})
                for k,b in batches.items():
                    measures[k][j] = overlaps(coords[j],labels[j],b)
            base = np.maximum(measures['native'],measures['views'])
            for role,job in final.items():
                core = base if role=='budget' else np.maximum(base,measures['teacher' if role=='paired' else 'extra'])
                origin = measures['extra'] if role!='full' else np.zeros_like(base)
                absent = measures[role][:,0]<.25
                parts = partition(absent,core,origin)
                for group,mask in groups.items():
                    if not mask.any():
                        continue
                    out = dict(family=family,seed=seed,stage=role,job=job,group=group,targets=int(mask.sum()),
                               no_output25=int((mask&absent).sum()),
                               **{k:int((m&mask).sum()) for k,m in parts.items()})
                    for name in ('native','views','teacher','extra'):
                        for col,label in enumerate(('any','same')):
                            out['coverage_'+name+'_'+label+'50'] = int(((measures[name][:,col]>=.50)&mask).sum())
                    out['raw_any25'] = int(((core[:,0]>=.25)&mask).sum())
                    out['raw_total_same50'] = int((mask&(core[:,1]>=.5)).sum())
                    results.append(out)
            print(family,seed,len(results),flush=True)
    table(root/'view_coverage.csv',results)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'scale_complement.json')
    run(**vars(cli.parse_args()))
