"""Matched seed test of delayed selection after returning to whole panoramas."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv

import numpy as np

try:
    from .admission_export import run as export
    from .admission_replay import DEFAULT, run as replay
    from .audit import annotation, check, read, save, table
    from .paired import resample
    from .series import effect, measure
    from .support import classes
    from .view_series import (RETURN_ARMS, RETURN_EXTRA, RETURN_HASH, RETURN_PARENT, SEEDS,
                              keys, paired_job)
except ImportError:
    from admission_export import run as export
    from admission_replay import DEFAULT, run as replay
    from audit import annotation, check, read, save, table
    from paired import resample
    from series import effect, measure
    from support import classes
    from view_series import (RETURN_ARMS, RETURN_EXTRA, RETURN_HASH, RETURN_PARENT, SEEDS,
                             keys, paired_job)


PANEL = 'continuation'
POLICIES = ('band_joint','budget')
STAGES = ('original','sector_only','sector_late','protected')


def job_map():
    return {keys(tag,arm,seed,policy)[1]:(tag,arm,seed,policy) for seed in SEEDS
            for tag,arm in RETURN_ARMS.items() for policy in POLICIES}


def differences():
    for tag in RETURN_ARMS:
        for policy in POLICIES:
            prefix = tag+'_'+policy+'_'
            for left,right in (('sector_only','original'),('sector_late','original'),
                               ('protected','original'),('sector_late','sector_only'),
                               ('protected','sector_only'),('protected','sector_late')):
                yield tag,policy,left+'_minus_'+right,{prefix+left:1,prefix+right:-1}
        yield tag,'budget_vs_band','interaction_late',{
            tag+'_budget_sector_late':1,tag+'_band_joint_sector_late':-1,
            tag+'_budget_original':-1,tag+'_band_joint_original':1}


def collect(base,complete):
    plan = {j['id']:j for j in read(base/'plan.json')['queue']}
    tests,counts = resample(annotation('novel'),2000,'scene')
    gt = annotation('novel')
    _,meta,_ = classes(gt)
    common = np.array([bool(r['supported']) for r in meta.values() if r['small_gt']])
    records = defaultdict(dict)
    rows = []
    with (base/'admission_continuation.csv').open(encoding='utf-8-sig') as stream:
        measurements = {(x['job'],x['method']):x for x in csv.DictReader(stream)}
    for job,(tag,arm,seed,policy) in job_map().items():
        train = keys(tag,arm,seed,policy)[0]
        if not (base/job/'audit.json').is_file():
            check(not complete,'missing original '+job)
            continue
        parent = read(base/job/'done.json')
        paired_job(read(base/train/'done.json'),parent,plan[train],plan[job],seed,arm,
                   RETURN_EXTRA[policy],RETURN_PARENT,RETURN_HASH)
        for stage in STAGES:
            key = job if stage=='original' else 'ad_'+job+'_'+stage
            if not (base/key/'done.json').is_file():
                check(not complete,'missing CPU export '+key)
                continue
            entry = measurements[job,stage]
            if stage!='original':
                result = read(base/key/'done.json')
                check(result['job']['source']==job and result['reference_sha256']==parent['predictions_sha256']
                      and result['job']['profile']==stage and result['job']['seed']==seed and
                      result['input_sha256']==parent['input_sha256'] and result['local_replay'] and
                      result['predictions_sha256']==entry['output_sha256']==read(base/key/'audit.json')['predictions_sha256'],
                      'unexpected continuation export')
            val,draws = measure(base,key,gt,counts,common)
            check(all(abs(val[k]-float(entry[k.removeprefix('Novel_')]))<1.e-6 for k in ('Novel_AP_s','Novel_AP50_s'))
                  and abs(val['Novel_AP50']-float(entry['Novel_AP50']))<1.e-6,'inconsistent AP')
            val.update({k:float(entry[k]) for k in ('small_hits','u8_hits','tp122','tp614')})
            records[tag+'_'+policy+'_'+stage][seed] = val,draws
            rows.append(dict(job=key,arm=tag,policy=policy,seed=seed,stage=stage,**val))
    results,raw = [],{}
    for tag,policy,test,coefficients in differences():
        rec = effect(records,coefficients,len(tests))
        if rec is None:
            check(not complete,'unmatched conditions')
            continue
        raw[tag+'_'+policy+'_'+test] = rec
        for metric,y in rec['effect'].items():
            levels = dict(zip(rec['matched_seeds'],y['per_seed']))
            interval = rec['scene_intervals'].get(metric,(None,None))
            results.append(dict(arm=tag,policy=policy,contrast=test,metric=metric,
                                delta=y['mean'],sd=y['sd'],low=interval[0],high=interval[1],
                                **{'seed_'+str(k):levels.get(k) for k in SEEDS}))
    check(rows and results and (not complete or len(rows)==72 and len(raw)==39),'missing repeated measures')
    table(base/'admission_series.csv',rows)
    table(base/'admission_effects.csv',results)
    save(base/'admission_effects.json',dict(draws=2000,scope='within_source_scene',source=RETURN_HASH,
                                                 seed_role='continuation_only',effects=raw))
    print(len(rows),'continuation observations and',len(raw),'comparisons')


def run(base,complete=False,only=None,report_only=False):
    cfg = DEFAULT.parent/'admission.json'
    spec = read(cfg)['panels'][PANEL]
    check(spec['jobs']==list(job_map()) and spec['methods']==list(STAGES) and
          not (only and (report_only or complete)),'invalid continuation schedule')
    if not report_only:
        replay(base,cfg,PANEL,only,complete)
        todo = [j for j in only or spec['jobs'] if (base/j/'audit.json').is_file() and
                not all((base/('ad_'+j+'_'+s)/'done.json').is_file() for s in STAGES[1:])]
        if todo:
            export(base,PANEL,todo,STAGES[1:])
    if not only:
        collect(base,complete)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--report-only',action='store_true')
    run(**vars(cli.parse_args()))
