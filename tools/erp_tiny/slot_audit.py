"""Disjoint novel miss categories after final truncation. RPN comparisons are native-view only."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .small_crossings import annotation, check, masks, sources, read, table
    from .fusion import by_image, intersection
except ImportError:
    from small_crossings import annotation, check, masks, sources, read, table
    from fusion import by_image, intersection


def trials():
    yield 'original',3407,'native','n90','n90'
    for family in ('rb_tight','rb_context'):
        for seed in (3407,3408,3409):
            tail = '' if seed==3407 else '_'+str(seed)
            key = family+tail
            native = key+'_check'
            yield family,seed,'native',native,native
            yield family,seed,'budget','ag_'+key+'_bands',native
            yield family,seed,'full','sc_'+key+'_boxes',native
            yield family,seed,'paired','td_'+key+'_confident',native


def classify(ious,labels,y,hit):
    n = len(y)
    if ious.shape!=(n,len(labels)) or hit.shape!=(n,):
        raise ValueError('inconsistent matching problem')
    same = labels[None,:]==y[:,None]
    best = np.where(same,ious,0.).max(1,initial=0.)
    any_label = ious.max(1,initial=0.)
    if (best[hit]<.5-1.e-8).any():
        raise ValueError('positive without a plausible overlap')
    failed = ~hit
    conflict = failed & (best>=.5)
    wrong = failed & (best<.5) & (any_label>=.5)
    near = failed & (any_label<.5) & (best>=.25)
    off = failed & (any_label<.5) & (best<.25) & (any_label>=.25)
    absent = failed & (any_label<.25)
    parts = dict(hit=hit,conflict=conflict,other_label=wrong,same_near=near,other_near=off,no_overlap25=absent)
    if not (np.sum(list(parts.values()),axis=0)==1).all():
        raise ValueError('not a partition')
    return parts


def run(root):
    gt = annotation('novel')
    ids,groups = masks(gt,sources(gt))
    locations = defaultdict(list)
    boxes,labels = [],[]
    for j,k in enumerate(ids):
        a = gt.anns[k]
        x,y,w,h = a['bbox']
        boxes.append([x,y,x+w,y+h])
        labels.append(a['category_id'])
        locations[a['image_id']].append(j)
    boxes,labels = np.asarray(boxes),np.asarray(labels)
    result,errors = [],[]
    for family,seed,stage,key,native in trials():
        raw = (root/key/'predictions.bbox.json').read_bytes()
        pin = sha256(raw).hexdigest()
        audit = read(root/key/'audit.json')
        check(audit['predictions_sha256']==pin==read(root/key/'done.json')['predictions_sha256'],
              'changed output '+key)
        if family!='original':
            check(read(root/key/'done.json')['input_sha256']==read(root/native/'done.json')['input_sha256'],
                  'wrong student checkpoint')
        with np.load(root/key/'per_gt.npz',allow_pickle=False) as a:
            check(np.array_equal(a['ids'],ids),'changed ordering')
            hit = a['matches'][:,0].astype(bool)
        with np.load(root/native/'proposal_iou.npz',allow_pickle=False) as a:
            check(np.array_equal(a['ids'],ids) and a['ious'].shape==(len(ids),3),'wrong RPN data')
            native_hit = a['ious'][:,-1]>=.5
        lookup = by_image(json.loads(raw))
        totals,confusions = defaultdict(lambda:np.zeros(len(ids),bool)),Counter()
        for image,j in locations.items():
            rows = lookup.get(image,np.empty((0,6)))
            ov = intersection(boxes[j],rows[:,2:])
            parts = classify(ov,rows[:,0],labels[j],hit[j])
            for name,flags in parts.items():
                totals[name][j] = flags
            for pos in np.flatnonzero(parts['other_label']&groups['small'][j]):
                truth = int(labels[j[pos]])
                predicted = int(rows[ov[pos].argmax(),0])
                confusions[truth,predicted] += 1
        for (truth,predicted),count in sorted(confusions.items()):
            errors.append(dict(job=key,family=family,stage=stage,seed=seed,truth=gt.cats[truth]['name'],
                               best_overlap_class=gt.cats[predicted]['name'],targets=count))
        check(np.array_equal(totals['hit'],hit) and
              int(hit[groups['small']].sum())==round(audit['slices']['coco_small']['match50']*2346/100.),
              'hit count disagrees with original audit')
        for group,mask in groups.items():
            if not mask.any():
                continue
            counts = {k:int(v[mask].sum()) for k,v in totals.items()}
            check(sum(counts.values())==int(mask.sum()),'nonexclusive error types')
            result.append(dict(job=key,family=family,stage=stage,seed=seed,group=group,
                           targets=int(mask.sum()),**counts,native=native,
                           native_rpn1000=int(native_hit[mask].sum()),
                           hit_without_native_overlap=int((hit&~native_hit&mask).sum()),
                           absent_after_native_overlap=int((totals['no_overlap25']&native_hit&mask).sum()),
                           predictions_sha256=pin))
        print(key,int(hit[groups['small']].sum()),flush=True)
    table(root/'slot_errors.csv',result)
    table(root/'slot_confusions.csv',errors)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
