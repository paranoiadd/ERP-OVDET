"""Fixed weights, fixed per-frame label slots. Match all scale policies over three continuations."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .bag_effects import (DEFAULT, SEEDS, annotation, check, classes, effect, measure, read, resample,
                              save, scores, table)
except ImportError:
    from bag_effects import (DEFAULT, SEEDS, annotation, check, classes, effect, measure, read, resample,
                             save, scores, table)


FAMILIES = ('student','whole','rb_tight','rb_context')
METHODS = ('identity','repeat','replace','joint','boxes')


def contrasts():
    for family in FAMILIES:
        for i,stage in enumerate(METHODS):
            for ref in METHODS[:i]:
                yield family,stage+'_minus_'+ref,{family+'_'+stage:1,family+'_'+ref:-1}
        yield family,'interaction',{family+'_joint':1,family+'_repeat':-1,
                                    family+'_replace':-1,family+'_identity':1}
    for family in ('student','rb_context','rb_tight'):
        for stage in ('identity','boxes'):
            yield family+'_minus_whole',stage,{family+'_'+stage:1,'whole_'+stage:-1}
        yield family+'_minus_whole','interaction',{family+'_boxes':1,'whole_boxes':-1,
                                                    family+'_identity':-1,'whole_identity':1}


def run(root,recipe,complete=False):
    cfg = read(recipe)
    history = {}
    for panel in ('main','seeds'):
        with (root/('scale_complement_'+panel+'.csv')).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                key = r['base'],r['case']
                check(key not in history and r['base'] in cfg['panels'][panel]['jobs'] and
                      r['case'] in cfg['panels'][panel]['cases'],'invalid experiment map')
                history[key] = r
    gt = annotation('novel')
    tests,counts = resample(gt,2000,'scene')
    stamp = sha256(b''.join(Path(__file__).with_name(k+'.py').read_bytes()
                   for k in ('audit','paired','edge_effects'))+counts.tobytes()+
                   str(gt.dataset).encode()).hexdigest()
    _,meta,_ = classes(gt)
    common = np.array([bool(r['supported']) for r in meta.values() if r['small_gt']])
    records,rows = defaultdict(dict),[]
    for family in FAMILIES:
        for seed in SEEDS:
            key = family+('' if seed==3407 else '_'+str(seed))
            source = cfg['jobs'][key]['head']
            original = read(root/source/'done.json')
            expected = read(root/source/'audit.json')
            for mode in METHODS:
                if (key,mode) not in history:
                    check(not complete,'missing '+key+' '+mode)
                    continue
                rec = history[key,mode]
                job = rec['job']
                done = read(root/job/'done.json')
                info = read(root/job/'audit.json')
                check(rec['output']==done['predictions_sha256']==info['predictions_sha256']
                      and done['input_sha256']==original['input_sha256'] and done['job']['seed']==seed
                      and info['boxes']==expected['boxes'] and not done.get('external_teacher')
                      and not done.get('extra_model') and info['scores']['Base_AP50']==expected['scores']['Base_AP50'],
                      'not a paired student')
                if mode!='identity':
                    check(done['reference_sha256']==original['predictions_sha256']
                          and done['proof']['inputs']==cfg['jobs'][key] and
                          done['job']['source']==source and done['proof']['code']==rec['code'],
                          'mismatched input set')
                else:
                    check(job==source,'substituted baseline')
                val,draws = measure(root,job,gt,counts,common)
                for m,v in scores(root,job,gt,counts,stamp).items():
                    if m=='AP50':
                        check(np.allclose(v,draws['Novel_AP50'],atol=1.e-7,rtol=0.),'different AP50')
                    draws['Novel_'+m] = v
                for field,group,m in [('small_hits','coco_small','match50'),('small_hits75','coco_small','match75'),
                                     ('u8_hits','u8','match50')]:
                    level = info['slices'][group]
                    val[field] = round(level['gt']*level[m]/100.)
                    check(val[field]==int(rec[field]),'invalid hit count')
                records[family+'_'+mode][seed] = val,draws
                rows.append(dict(arm=family,case=mode,seed=seed,job=job,**val))
                print(job,round(val['Novel_AP_s'],4),round(val['Novel_AP'],4),flush=True)
    summary,outputs = [],{}
    for name,key,formula in contrasts():
        rec = effect(records,formula,len(tests))
        if not rec:
            check(not complete,'missing comparison')
            continue
        check(not complete or sorted(rec['matched_seeds'])==sorted(SEEDS),'not all three seeds')
        outputs[name+'_'+key] = rec
        for k,v in rec['effect'].items():
            lo,hi = rec['scene_intervals'].get(k,(None,None))
            vals = dict(zip(rec['matched_seeds'],v['per_seed']))
            summary.append(dict(arm=name,contrast=key,metric=k,delta=v['mean'],sd=v['sd'],
                                low=lo,high=hi,**{'s'+str(s):vals.get(s) for s in SEEDS}))
    check(summary and (not complete or (len(rows)==60 and len(outputs)==53)),'unmatched scale records')
    label = 'scale_complement' if complete else 'scale_partial'
    table(root/(label+'_series.csv'),rows)
    table(root/(label+'_effects.csv'),summary)
    save(root/(label+'_effects.json'),dict(draws=2000,scope='shared scene draws, fixed 90k parent',
         seed_role='4k continuation only',effects=outputs))
    print(len(rows),'measurements',len(outputs),'comparisons')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'scale_complement.json')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
