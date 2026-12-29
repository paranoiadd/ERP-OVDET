"""Compare pre-RoI, decoded, post-NMS and truncated coverage for an opt-in view probe."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .proposals import ViewStageCache
    from .small_crossings import annotation, check, masks, sources, read, table
    from .view_coverage import overlaps
except ImportError:
    from proposals import ViewStageCache
    from small_crossings import annotation, check, masks, sources, read, table
    from view_coverage import overlaps


def unpack(arrays):
    views = arrays['views']
    check(views.ndim==2 and views.shape[1]==5 and len(set(map(tuple,views)))==len(views),
          'duplicate view record')
    stages = {}
    for stage in ViewStageCache.stages:
        batch = arrays[stage]
        offsets = arrays[stage+'_offsets']
        check(offsets.shape==(len(views)+1,) and offsets[0]==0 and offsets[-1]==len(batch) and
              (np.diff(offsets)>=0).all() and (np.diff(offsets)<=(100 if stage=='kept' else 1000)).all()
              and batch.shape==(len(batch),6) and np.isfinite(batch).all(),'wrong stage shape')
        stages[stage] = [batch[a:b] for a,b in zip(offsets,offsets[1:])]
    for j,v in enumerate(views):
        check(np.array_equal(stages['kept'][j],stages['wide'][j][:100]),'changed NMS prefix')
        for name in ('rpn','wide'):
            s = stages[name][j][:,4]
            check((np.diff(s)<=1.e-6).all(),'proposal scores must be sorted')
        yield v,{k:values[j][:,[5,4,0,1,2,3]] for k,values in stages.items()}


def run(root,job,reference):
    folder = root/job
    meta = read(folder/'done.json')
    baseline = read(root/reference/'done.json')
    check(meta['job']['save']=='view_stages' and meta['job']['profile']=='combo_nested_budget_band_joint'
          and all(meta['job'][k]==baseline['job'][k] for k in ('source','profile','seed','config'))
          and baseline['input_sha256']==meta['input_sha256'],'changed diagnostic profile or detector')
    for target,record in [(folder,meta),(root/reference,baseline)]:
        check(sha256((target/'predictions.bbox.json').read_bytes()).hexdigest()==record['predictions_sha256'],
              'wrong exported detections')
    check(meta['predictions_sha256']==baseline['predictions_sha256'],'probe changed final outputs')
    gt = annotation('novel')
    ids,groups = masks(gt,sources(gt))
    positions = defaultdict(list)
    coords,labels = [],[]
    for j,k in enumerate(ids):
        a = gt.anns[k]
        positions[a['image_id']].append(j)
        x,y,w,h = a['bbox']
        coords.append([x,y,x+w,y+h])
        labels.append(a['category_id'])
    coords,labels = np.asarray(coords),np.asarray(labels)
    path = folder/'view_stages.npz'
    check(sha256(path.read_bytes()).hexdigest()==meta['view_stages_sha256'],'invalid probe')
    scores = defaultdict(lambda:np.zeros((len(ids),2)))
    with np.load(path,allow_pickle=False) as arrays:
        views = arrays['views']
        check(len(views)==meta['view_stages']==3402 and len(set(views[:,0]))==1228
              and set(views[views[:,1]<0,0])==set(gt.imgs),'wrong view count')
        for (i,top,_,_,_),stages in unpack(arrays):
            j = positions[i]
            if not j:
                continue
            streams = dict(rpn100=stages['rpn'][:100],rpn300=stages['rpn'][:300],
                           rpn1000=stages['rpn'],decoded=stages['decoded'],
                           nms1000=stages['wide'],nms100=stages['kept'])
            for name,det in streams.items():
                value = overlaps(coords[j],labels[j],det)
                for kind in ('native' if top<0 else 'magnified','union'):
                    scores[kind,name][j] = np.maximum(scores[kind,name][j],value)
    output = []
    for (view,name),v in scores.items():
        for group,mask in groups.items():
            if mask.any():
                output.append(dict(view=view,stage=name,group=group,gt=int(mask.sum()),
                           any25=int((v[mask,0]>=.25).sum()),any50=int((v[mask,0]>=.5).sum()),
                           correct50=None if name.startswith('rpn') else int((v[mask,1]>=.5).sum())))
    table(folder/'view_stage_counts.csv',output)
    print(len(output),'coverage cells')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--job',default='probe_rb_context_stages')
    cli.add_argument('--reference',default='yb_context_band_joint')
    run(**vars(cli.parse_args()))
