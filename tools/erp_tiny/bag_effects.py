"""Compare small-region distillation after fixed student calibration using matched scenes and seeds."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

try:
    from .bag_geometry import STAGES, DEFAULT, entry
    from .edge_effects import scores
    from .router_series import (annotation, check, classes, effect, measure, paired_job, read, resample,
        save, table, RETURN_EXTRA, RETURN_HASH, RETURN_PARENT, SEEDS)
    from .view_series import RETURN_BAGS
except ImportError:
    from bag_geometry import STAGES, DEFAULT, entry
    from edge_effects import scores
    from router_series import (annotation, check, classes, effect, measure, paired_job, read, resample,
        save, table, RETURN_EXTRA, RETURN_HASH, RETURN_PARENT, SEEDS)
    from view_series import RETURN_BAGS


ARMS = ('whole','shift','context','tight')


def comparisons():
    for name in ARMS:
        for ref,mode in combinations(STAGES,2):
            yield name,mode+'_minus_'+ref,{name+'_'+mode:1,name+'_'+ref:-1}
    for right,left in combinations(ARMS,2):
        for stage in STAGES:
            delta = {left+'_'+stage:1,right+'_'+stage:-1}
            yield left+'_minus_'+right,stage,delta
            if stage!='original':
                yield left+'_minus_'+right,'interaction_'+stage,dict(
                    delta,**{left+'_original':-1,right+'_original':1})


def run(root,recipe,complete=False):
    plan = {j['id']:j for j in read(root/'plan.json')['queue']}
    jobs = read(recipe)['jobs']
    gt = annotation('novel')
    tests,counts = resample(gt,2000,'scene')
    stamp = sha256(b''.join(Path(__file__).with_name(k+'.py').read_bytes()
                   for k in ('audit','paired','edge_effects'))+counts.tobytes()+
                   str(gt.dataset).encode()).hexdigest()
    _,meta,_ = classes(gt)
    common = np.array([bool(r['supported']) for r in meta.values() if r['small_gt']])
    records,rows = defaultdict(dict),[]
    for name,rec in jobs.items():
        arm,seed,train = rec['arm'],rec['seed'],rec['source']
        tag = arm if arm=='whole' else 'rb_'+arm
        source = read(root/name/'done.json')
        paired_job(read(root/train/'done.json'),source,plan[train],plan[name],seed,RETURN_BAGS[tag],
                   RETURN_EXTRA['budget'],RETURN_PARENT,RETURN_HASH)
        for stage in STAGES:
            key = name if stage=='original' else rec[stage]
            if not (root/key/'done.json').exists():
                check(not complete,'missing '+key)
                continue
            info = read(root/key/'audit.json')
            done = read(root/key/'done.json')
            check(not done.get('extra_model') and not done.get('external_teacher') and
                  done['job']['seed']==seed and done['input_sha256']==source['input_sha256']
                  and done['predictions_sha256']==info['predictions_sha256'],'wrong source '+key)
            if stage!='original':
                parent = name if stage=='protected' else rec['protected']
                check(done['job']['source']==parent and
                      done['reference_sha256']==read(root/parent/'done.json')['predictions_sha256'],
                      'missing predecessor '+key)
            row = entry(key,rec,stage,info)
            val,draws = measure(root,key,gt,counts,common)
            standard = scores(root,key,gt,counts,stamp)
            for m,v in standard.items():
                if m=='AP50':
                    check(np.allclose(v,draws['Novel_AP50'],atol=1.e-7,rtol=0.),'inconsistent scene draws')
                draws['Novel_'+m] = v
            for m in ('small_hits','small_hits75','u8_hits'):
                val[m] = row[m]
            label = arm+'_'+stage
            check(seed not in records[label],'duplicate pair')
            records[label][seed] = val,draws
            rows.append(dict(job=key,arm=arm,seed=seed,stage=stage,**val))
            print(key,round(val['Novel_AP_s'],3),round(val['Novel_AP'],3),flush=True)
    outputs,summary = {},[]
    for group,contrast,formula in comparisons():
        rec = effect(records,formula,len(tests))
        if not rec:
            check(not complete,'missing contrast '+group)
            continue
        check(not complete or sorted(rec['matched_seeds'])==sorted(SEEDS),'unpaired seeds')
        outputs[group+'_'+contrast] = rec
        for metric,level in rec['effect'].items():
            lo,hi = rec['scene_intervals'].get(metric,(None,None))
            vals = dict(zip(rec['matched_seeds'],level['per_seed']))
            summary.append(dict(arm=group,contrast=contrast,metric=metric,delta=level['mean'],
                                sd=level['sd'],low=lo,high=hi,**{'s'+str(s):vals.get(s) for s in SEEDS}))
    check(summary and (not complete or (len(rows)==48 and len(outputs)==66)),'incomplete bag study')
    prefix = 'bag_calibrated' if complete else 'bag_partial'
    table(root/(prefix+'_series.csv'),rows)
    table(root/(prefix+'_effects.csv'),summary)
    save(root/(prefix+'_effects.json'),dict(parent=RETURN_PARENT,parent_sha256=RETURN_HASH,
         draws=2000,resampling='paired within source by scene, then mean of seed differences',
         seed_role='4k continuation only',effects=outputs))
    print(len(rows),'settings',len(outputs),'comparisons')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'bag_geometry.json')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
