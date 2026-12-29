"""Uncertainty for standard AP over all ten IoU thresholds. Resample complete scenes."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .audit import annotation, check, evaluate, read, table
    from .edge_audit import predictions
    from .paired import resample, weighted_ap
    from .prepare import DEFAULT
except ImportError:
    from audit import annotation, check, evaluate, read, table
    from edge_audit import predictions
    from paired import resample, weighted_ap
    from prepare import DEFAULT


def all_iou(ev,counts):
    index = {k:i for i,k in enumerate(sorted(ev.params.imgIds))}
    groups = defaultdict(list)
    for obj in ev.evalImgs:
        if obj is not None and obj['aRng']==ev.params.areaRng[0]:
            groups[obj['category_id']].append(obj)
    check(np.allclose(ev.params.iouThrs,np.linspace(.50,.95,10)) and len(index)==counts.shape[1],
          'incompatible COCO controls')
    classes = []
    for c in ev.params.catIds:
        records = groups[c]
        gt = np.zeros(len(index),np.int32)
        for item in records:
            gt[index[item['image_id']]] = np.count_nonzero(~item['gtIgnore'].astype(bool))
        check(gt.sum()>0,'empty category')
        score = np.concatenate([np.asarray(item['dtScores']) for item in records])
        order = np.argsort(-score,kind='stable')
        img = np.concatenate([np.full(len(item['dtScores']),index[item['image_id']],np.int32)
                              for item in records])
        ignored = np.concatenate([item['dtIgnore'] for item in records],axis=1)
        hits = np.concatenate([item['dtMatches'] for item in records],axis=1)>0
        values = []
        for j in range(10):
            keep = order[~ignored[j,order]]
            values.append(weighted_ap(gt,img[keep],hits[j,keep],score[keep],counts))
        classes.append(np.array(values))
    result = np.nanmean(classes,axis=0)
    return dict(AP50=result[0],AP75=result[5],AP=result.mean(0))


def scores(root,name,gt,counts,stamp):
    rows = predictions(root,name)
    audit = read(root/name/'audit.json')
    path = root/'ap_all'/(name+'.npz')
    match = stamp+audit['predictions_sha256']
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            check(f['identity'].item()==match,'different standard-AP analysis')
            result = {k:f[k] for k in ('AP','AP50','AP75')}
    else:
        path.parent.mkdir(exist_ok=True)
        _,_,ev = evaluate(gt,rows)
        result = all_iou(ev,counts)
        with path.with_suffix('.partial').open('wb') as f:
            np.savez_compressed(f,identity=match,**result)
        path.with_suffix('.partial').replace(path)
    for k,v in result.items():
        check(v.shape==(len(counts),) and np.isfinite(v).all() and
              abs(v[0]-audit['scores']['Novel_'+k])<1.e-7,'COCO full-sample mismatch '+name+' '+k)
    return result


def describe(values,tests):
    lo,hi = np.percentile(values[len(tests):],[2.5,97.5])
    return dict(value=values[0],low=lo,high=hi,**{k:values[i] for i,k in enumerate(tests) if i})


def run(root,recipe,complete=False):
    cfg = read(recipe)
    jobs,comparisons = cfg['jobs'],cfg['pairs']
    check(len(jobs)==len(set(jobs)) and all(a in jobs and b in jobs and a!=b for a,b in comparisons)
          and len({tuple(r) for r in comparisons})==len(comparisons),'invalid comparisons')
    gt = annotation('novel')
    tests,counts = resample(gt,2000,'scene')
    stamp = sha256(b''.join(Path(__file__).with_name(k+'.py').read_bytes()
                  for k in ('audit','paired','edge_effects'))+counts.tobytes()+
                  str(gt.dataset).encode()).hexdigest()
    data,summary,effects = {},[],[]
    for job in jobs:
        if not (root/job/'audit.json').exists():
            check(not complete,'missing '+job)
            continue
        data[job] = scores(root,job,gt,counts,stamp)
        for name,value in data[job].items():
            summary.append(dict(job=job,metric=name,**describe(value,tests)))
        table(root/'standard_intervals.csv',summary)
        print(job,round(data[job]['AP'][0],4),flush=True)
    for ref,key in comparisons:
        if not (ref in data and key in data):
            continue
        for name,value in data[key].items():
            effects.append(dict(reference=ref,candidate=key,metric=name,
                                **describe(value-data[ref][name],tests)))
    if effects:
        table(root/'standard_effects.csv',effects)
    check(summary and (not complete or len(effects)==3*len(comparisons)),'incomplete AP statistics')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'standard_effects.json')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
