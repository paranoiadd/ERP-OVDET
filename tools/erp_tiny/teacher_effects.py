"""Estimate matched changes for the detector pair over 3 continuation seeds with the same teacher."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

try:
    from .bag_effects import (DEFAULT, SEEDS, annotation, check, classes, effect, measure, read, resample,
                              save, scores, table)
except ImportError:
    from bag_effects import (DEFAULT, SEEDS, annotation, check, classes, effect, measure, read, resample,
                             save, scores, table)


def contrasts(cfg):
    for family in cfg['families']:
        for left,right in [('student','bands'),('student','confident'),
                           ('mix','bands'),('bands','agree'),('bands','anchor'),
                           ('bands','confident'),('anchor','confident'),('agree','confident')]:
            yield family,right+'_minus_'+left,{family+'_'+right:1,family+'_'+left:-1}
    for ref,other in combinations(cfg['families'],2):
        for case in ('student','bands','agree','confident'):
            yield other+'_minus_'+ref,case,{other+'_'+case:1,ref+'_'+case:-1}
        yield other+'_minus_'+ref,'interaction',{other+'_confident':1,other+'_bands':-1,
                                                   ref+'_confident':-1,ref+'_bands':1}


def run(root,recipe):
    cfg = read(recipe)
    source = read(recipe.with_name(cfg['sources']))
    with (root/'teacher_series.csv').open(encoding='utf-8-sig') as f:
        history = list(csv.DictReader(f))
    items = {(r['base'],r['case']):r for r in history}
    check(len(history)==len(items)==len(cfg['cases'])*len(cfg['seeds'])*len(cfg['families'])
          and sorted(SEEDS)==cfg['seeds'] and len(set(r['code'] for r in history))==1,'incomplete teacher series')
    gt = annotation('novel')
    tests,counts = resample(gt,2000,'scene')
    stamp = sha256(b''.join(Path(__file__).with_name(k+'.py').read_bytes() for k in
                            ('audit','paired','edge_effects'))+counts.tobytes()+str(gt.dataset).encode()).hexdigest()
    _,meta,_ = classes(gt)
    common = np.array([bool(r['supported']) for r in meta.values() if r['small_gt']])
    examples,summary,outputs = [],[],{}
    saved = defaultdict(dict)
    for family in cfg['families']:
        for seed in cfg['seeds']:
            key = family+('' if seed==3407 else '_'+str(seed))
            spec = source['jobs'][key]
            ref = read(root/spec['head']/'done.json')
            check(ref['job']['seed']==seed and not ref['external_teacher'] and
                  ref['input_sha256']==read(root/spec['budget']/'done.json')['input_sha256'],'wrong continuation')
            for mode in ['student',*cfg['cases']]:
                name = spec['head'] if mode=='student' else items[key,mode]['job']
                info = read(root/name/'audit.json')
                done = read(root/name/'done.json')
                pin = done['predictions_sha256']
                check(pin==info['predictions_sha256']==sha256((root/name/'predictions.bbox.json').read_bytes()).hexdigest()
                      and done['job']['seed']==seed and not done.get('extra_model')
                      and bool(done['external_teacher'])==(mode!='student'),'wrong detector combination')
                if mode!='student':
                    item = items[key,mode]
                    check(item['checkpoint']==ref['input_sha256'] and item['output']==pin
                          and item['source']==spec['budget'] and int(item['seed'])==seed,'unmatched source')
                    if key=='student':
                        check(name==cfg['reference'][mode],'initial control changed')
                    else:
                        check(name=='td_'+key+'_'+mode and done['input_sha256']==ref['input_sha256']
                              and item['code']==done['proof']['code'],'changed replay')
                val,draws = measure(root,name,gt,counts,common)
                for metric,x in scores(root,name,gt,counts,stamp).items():
                    if metric=='AP50':
                        check(np.allclose(x,draws['Novel_AP50'],atol=1.e-7,rtol=0.),'different AP50')
                    draws['Novel_'+metric] = x
                for field,group,m in [('small_hits','coco_small','match50'),('small_hits75','coco_small','match75'),
                                     ('u8_hits','u8','match50')]:
                    level = info['slices'][group]
                    val[field] = round(level['gt']*level[m]/100.)
                    if mode!='student':
                        check(val[field]==int(item[field]),'incorrect positive count')
                saved[family+'_'+mode][seed] = val,draws
                examples.append(dict(arm=family,case=mode,seed=seed,job=name,**val))
                print(name,round(val['Novel_AP_s'],4),round(val['Novel_AP50_s'],4),flush=True)
    for group,key,formula in contrasts(cfg):
        out = effect(saved,formula,len(tests))
        check(out and out['matched_seeds']==sorted(SEEDS),'missing pairs')
        outputs[group+'_'+key] = out
        for k,v in out['effect'].items():
            lo,hi = out['scene_intervals'].get(k,(None,None))
            summary.append(dict(arm=group,contrast=key,metric=k,delta=v['mean'],sd=v['sd'],low=lo,high=hi,
                       **{'s'+str(s):x for s,x in zip(out['matched_seeds'],v['per_seed'])}))
    table(root/'teacher_matched_series.csv',examples)
    table(root/'teacher_matched_effects.csv',summary)
    save(root/'teacher_matched_effects.json',dict(draws=2000,seed_role='4k continuation only',
              teacher='shared YOLO-World predictions',effects=outputs))
    print(len(examples),'measurements',len(outputs),'comparisons')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'teacher_series.json')
    run(**vars(cli.parse_args()))
