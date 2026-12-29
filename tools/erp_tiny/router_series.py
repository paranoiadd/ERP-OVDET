"""Paired 4k continuation comparisons for appearance and Base-conditioned localization."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from .audit import annotation, check, masks, read, save, table
    from .paired import resample
    from .router_study import indicators, registry
    from .series import effect, measure
    from .support import classes
    from .view_series import (RETURN_ARMS, RETURN_EXTRA, RETURN_HASH, RETURN_PAIRS, RETURN_PARENT,
                              SEEDS, keys, paired_job)
except ImportError:
    from audit import annotation, check, masks, read, save, table
    from paired import resample
    from router_study import indicators, registry
    from series import effect, measure
    from support import classes
    from view_series import (RETURN_ARMS, RETURN_EXTRA, RETURN_HASH, RETURN_PAIRS, RETURN_PARENT,
                             SEEDS, keys, paired_job)


def stages(tag,seed,style,geometry=False):
    train,job = keys(tag,RETURN_ARMS[tag],seed,'budget')
    name = ('student' if tag=='frames' else tag)+('' if seed==3407 else '_'+str(seed))
    arms = dict(original=job,protected='ad_'+job+'_protected',base='rt_'+name)
    if style:
        arms['joint'] = 'st_'+name+'_joint'
    if geometry:
        arms['sphere'] = 'ray_'+name+'_sphere'
        arms['own'] = 'ray_'+name+'_own_sphere'
        arms['projected'] = 'ag_'+name
        arms['bands'] = 'ag_'+name+'_bands'
    return train,arms


def contrasts(stages):
    for tag in RETURN_ARMS:
        for j,stage in enumerate(stages):
            for ref in stages[:j]:
                yield tag,stage+'_minus_'+ref,{tag+'_'+stage:1,tag+'_'+ref:-1}
    for left,right in RETURN_PAIRS:
        for stage in stages:
            yield left+'_minus_'+right,stage,{left+'_'+stage:1,right+'_'+stage:-1}
        for stage in stages[2:]:
            yield left+'_minus_'+right,'interaction_'+stage,{
                left+'_'+stage:1,right+'_'+stage:-1,left+'_protected':-1,right+'_protected':1}


def run(root,style=False,complete=False,geometry=False):
    style = style or geometry
    gt = annotation('novel')
    ids,_,gt_masks = masks(gt)
    tests,counts = resample(gt,2000,'scene')
    _,meta,_ = classes(gt)
    common = np.array([bool(r['supported']) for r in meta.values() if r['small_gt']])
    plan = {v['id']:v for v in read(root/'plan.json')['queue']}
    expected = registry(root,style)
    if geometry:
        plan_geo = read(Path(__file__).resolve().parents[2]/'configs/baron/ov_erp/tiny/geometry_records.json')
        expected.update({k:s['source'] for k,s in plan_geo['jobs'].items()})
    records = defaultdict(dict)
    rows = []
    labels = list(stages('frames',3407,style,geometry)[1])
    for seed in SEEDS:
        for tag,arm in RETURN_ARMS.items():
            train,items = stages(tag,seed,style,geometry)
            name = items['original']
            original = read(root/name/'done.json')
            paired_job(read(root/train/'done.json'),original,plan[train],plan[name],seed,arm,
                       RETURN_EXTRA['budget'],RETURN_PARENT,RETURN_HASH)
            for stage,job in items.items():
                if not (root/job/'done.json').exists():
                    check(not complete,'missing endpoint '+job)
                    continue
                done = read(root/job/'done.json')
                check(done['job']['seed']==seed and not done.get('external_teacher') and
                      not done.get('extra_model') and done['input_sha256']==original['input_sha256'] and
                      done['predictions_sha256']==read(root/job/'audit.json')['predictions_sha256'],
                      'incorrect prediction source '+job)
                if stage!='original':
                    parent = name if stage=='protected' else items['protected']
                    check((stage=='protected' or expected[job]==parent) and done['job']['source']==parent
                          and done['reference_sha256']==read(root/parent/'done.json')['predictions_sha256'],
                          'unmatched predecessor '+job)
                value,draws = measure(root,job,gt,counts,common)
                matched = indicators(root,job,ids,gt_masks['coco_small'])
                for mask in ('coco_small','u8'):
                    for j,t in enumerate((50,75)):
                        value[mask+'_hits'+str(t)] = int(matched[gt_masks[mask],j].sum())
                records[tag+'_'+stage][seed] = value,draws
                rows.append(dict(job=job,arm=tag,seed=seed,stage=stage,**value))
                print(job,*(round(value['Novel_'+k],4) for k in ('AP_s','AP50','AP')),flush=True)
    summary,effects = [],{}
    for tag,test,coefficients in contrasts(labels):
        rec = effect(records,coefficients,len(tests))
        if not rec:
            check(not complete,'missing contrast')
            continue
        check(not complete or sorted(rec['matched_seeds'])==sorted(SEEDS),'missing seed')
        effects[tag+'_'+test] = rec
        for metric,level in rec['effect'].items():
            arr = dict(zip(rec['matched_seeds'],level['per_seed']))
            interval = rec['scene_intervals'].get(metric,(None,None))
            summary.append(dict(arm=tag,contrast=test,metric=metric,delta=level['mean'],sd=level['sd'],
                              low=interval[0],high=interval[1],**{'s'+str(i):arr.get(i) for i in SEEDS}))
    check(rows and summary,'no paired observations')
    prefix = 'ray' if geometry else 'router'
    table(root/(prefix+'_series.csv'),rows)
    table(root/(prefix+'_effects.csv'),summary)
    save(root/(prefix+'_effects.json'),dict(parent=RETURN_PARENT,parent_sha256=RETURN_HASH,
         seed_role='4k continuation only',resampling='paired by scene within source, shared across seeds',
         draws=2000,effects=effects))
    print(len(rows),'settings',len(effects),'comparisons')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--style',action='store_true')
    cli.add_argument('--geometry',action='store_true')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
