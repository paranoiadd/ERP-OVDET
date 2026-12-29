"""Absolute scene intervals and leave-one-source-out sensitivity for fixed, non-CLIP recipes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import annotation, check, read, table
    from .edge_effects import scores
    from .paired import calculate, compute, resample
    from .small_crossings import sources
except ImportError:
    from audit import annotation, check, read, table
    from edge_effects import scores
    from paired import calculate, compute, resample
    from small_crossings import sources


def recipes():
    names = {'native':['n90']}
    for key,template in [('tight','sc_rb_tight{}_boxes'),('context','ag_rb_context{}_bands'),
                         ('bands','td_rb_context{}_bands'),('anchor','td_rb_context{}_anchor'),
                         ('confident','td_rb_context{}_confident')]:
        names[key] = [template.format(s) for s in ('','_3408','_3409')]
    return names


def held_out(groups):
    source = np.array(groups)
    tags = sorted(set(groups))
    masks = np.array([source!=s for s in tags],np.int32)
    check(len(tags)>1 and np.all(masks.sum(0)==len(tags)-1),'each image must be held out once')
    return ['full',*['exclude_'+s for s in tags]],np.vstack([np.ones_like(masks[0]),masks])


def summarize(samples,n_tests):
    # Axes are seeds, supported categories and replicates. The first replicates are deterministic.
    x = np.stack(samples)
    check(x.ndim==3 and 0<n_tests<x.shape[2] and np.isfinite(x[:,:,0]).all() and
          np.all(np.isnan(x)==np.isnan(x[:1])) and np.isfinite(x).any(axis=1).all(),
          'unmatched or empty category support')
    curve = np.nanmean(x,axis=1).mean(axis=0)
    bootstrap = curve[n_tests:]
    valid = np.isfinite(x[0,:,n_tests:]).all(axis=0)
    check(valid.any(),'no full-support draws')
    lo,hi = np.percentile(bootstrap,[2.5,97.5])
    a,b = np.percentile(bootstrap[valid],[2.5,97.5])
    return dict(estimate=curve[0],low=lo,high=hi,draws=len(bootstrap),complete=int(valid.sum()),
                complete_low=a,complete_high=b),curve[:n_tests]


def run(root):
    gt = annotation('novel')
    tests,counts = resample(gt,2000,'scene')
    stamp = sha256(b''.join(Path(__file__).with_name(k+'.py').read_bytes() for k in
                            ('audit','paired','edge_effects'))+counts.tobytes()+str(gt.dataset).encode()).hexdigest()
    metadata = sources(gt)
    ids = sorted(gt.imgs)
    subsets,w = held_out([metadata[i]['source'] for i in ids])
    check(len(subsets)==5 and np.array_equal(w[subsets.index('exclude_360datasets')],
          counts[tests.index('exclude_360datasets')]),'different source map')
    tags = [s[len('exclude_'):] for s in subsets[1:]]
    subsets += ['only_'+s for s in tags]
    w = np.vstack([w,1-w[1:]])
    small = [a for a in gt.anns.values() if a['area']<=1024 and not a.get('iscrowd')]
    categories = sorted(set(a['category_id'] for a in small))
    check(len(categories)==15,'unexpected label support')
    targets = dict.fromkeys(ids,0)
    for ann in gt.anns.values():
        targets[ann['image_id']] += int(ann['area']<=1024)
    check(sum(targets.values())==2346,'wrong small sample')
    support = {}
    for j,keep in enumerate(w):
        subset_ids = set(np.array(ids)[keep>0])
        for c in categories:
            selected = [a['image_id'] for a in small if a['image_id'] in subset_ids and a['category_id']==c]
            scenes = set((metadata[i]['source'],metadata[i]['group_id']) for i in selected)
            support[j,c] = len(selected),len(set(selected)),len(scenes)
    results,removals,details = [],[],[]
    for arm,names in recipes().items():
        caches,subsets_by_seed = [],[]
        for name,seed in zip(names,[3407,3408,3409]):
            folder = root/name
            done = read(folder/'done.json')
            audit = read(folder/'audit.json')
            raw = (folder/'predictions.bbox.json').read_bytes()
            check(done['job']['seed']==seed and not done.get('extra_model') and
                  bool(done.get('external_teacher'))==(arm in ('bands','anchor','confident')) and
                  audit['predictions_sha256']==done['predictions_sha256']==sha256(raw).hexdigest(),
                  'unexpected input '+name)
            series = compute(root,name,gt,counts,'scene')
            all_iou = scores(root,name,gt,counts,stamp)
            check(np.allclose(np.nanmean(series['AP50'],axis=0),all_iou['AP50'],rtol=0,atol=1e-7),
                  'different standard AP50')
            groups = calculate(gt,json.loads(raw),w)
            for metric,v in groups.items():
                check(np.allclose(v[:,[0,subsets.index('exclude_360datasets')]],
                      series[metric][:,[0,tests.index('exclude_360datasets')]],
                      rtol=0,atol=1e-7,equal_nan=True),'inconsistent source slice')
            caches.append(dict(**series,AP=all_iou['AP'][None,:]))
            subsets_by_seed.append(groups)
        for metric in caches[0]:
            summary,curve = summarize([r[metric] for r in caches],len(tests))
            results.append(dict(arm=arm,metric=metric,seeds=len(names),**summary,
                                **dict(zip(tests[1:],curve[1:])),jobs=' '.join(names)))
            if metric=='AP':
                continue
            v = np.stack([r[metric] for r in subsets_by_seed])
            check(np.all(np.isnan(v)==np.isnan(v[:1])) and np.isfinite(v).any(1).all(),
                  'different class masks')
            for j,subset in enumerate(subsets):
                supported = np.isfinite(v[0,:,j])
                if metric=='AP50_s':
                    check(len(supported)==len(categories),'unexpected small class order')
                    for ix,c in enumerate(categories):
                        total,images,scenes = support[j,c]
                        check(bool(total)==bool(supported[ix]),'incorrect category support')
                        if total:
                            details.append(dict(arm=arm,subset=subset,category_id=c,category=gt.cats[c]['name'],
                                targets=total,positive_images=images,positive_scenes=scenes,AP50_s=v[:,ix,j].mean(),
                                full_AP50_s=v[:,ix,0].mean()))
                removals.append(dict(arm=arm,metric=metric,subset=subset,images=int(w[j].sum()),
                    small=int(w[j]@list(targets.values())),classes=int(supported.sum()),
                    value=v[:,supported,j].mean(),same_classes_full=v[:,supported,0].mean()))
        print(arm,round(next(r['estimate'] for r in results if r['arm']==arm and r['metric']=='AP50_s'),4),
              len(names),flush=True)
    table(root/'scene_stability.csv',results)
    table(root/'source_stability.csv',removals)
    table(root/'source_classes.csv',details)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
