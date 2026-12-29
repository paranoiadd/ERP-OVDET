"""Pair score-only and protected-coordinate ablations on common draws of validation scenes."""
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


PANELS = {'confidence':('cf',('neutral','mutual','upward','shuffled')),
          'guard':('sg',('positions','protected','inverted'))}


def contrasts(modes):
    for k in modes:
        for ref in ('identity','boxes'):
            yield ref,k
    if 'protected' in modes:
        yield 'positions','protected'
        yield 'inverted','protected'
    if 'mutual' in modes:
        yield 'shuffled','mutual'
        yield 'neutral','mutual'
        yield 'neutral','upward'


def run(root,panel):
    recipe = DEFAULT.parent/('scale_'+panel+'.json')
    cfg = read(recipe)
    base = read(recipe.with_name(cfg['sources']))
    prefix,modes = PANELS[panel]
    check([x for x in cfg['cases'] if x!='original']==list(modes) and sorted(cfg['seeds'])==sorted(SEEDS),
          'unexpected recipes or seeds')
    with (root/('scale_'+panel+'.csv')).open(encoding='utf-8-sig') as f:
        history = list(csv.DictReader(f))
    records = {r['job']:r for r in history}
    check(len(history)==len(records)==len(cfg['families'])*len(cfg['seeds'])*len(cfg['cases']),
          'missing input cases')
    gt = annotation('novel')
    tests,counts = resample(gt,2000,'scene')
    stamp = sha256(b''.join(Path(__file__).with_name(k+'.py').read_bytes() for k in
                            ('audit','paired','edge_effects'))+counts.tobytes()+str(gt.dataset).encode()).hexdigest()
    _,meta,_ = classes(gt)
    common = np.array([bool(r['supported']) for r in meta.values() if r['small_gt']])
    examples,summary,outputs = [],[],{}
    for family in cfg['families']:
        saved = defaultdict(dict)
        for seed in cfg['seeds']:
            key = family+('' if seed==3407 else '_'+str(seed))
            source = base['jobs'][key]['head']
            parent = 'sc_'+key+'_boxes'
            ref = read(root/source/'done.json')
            original = read(root/parent/'done.json')
            check(original['reference_sha256']==ref['predictions_sha256'] and
                  original['input_sha256']==ref['input_sha256'],'different checkpoint')
            for mode in ('identity','boxes',*modes):
                name = {'identity':source,'boxes':parent}.get(mode,prefix+'_'+key+'_'+mode)
                info = read(root/name/'audit.json')
                done = read(root/name/'done.json')
                pin = done['predictions_sha256']
                check(done['input_sha256']==ref['input_sha256'] and not done['external_teacher'] and
                      not done['extra_model'] and done['job']['seed']==seed and info['boxes']==ref['boxes'] and
                      pin==info['predictions_sha256']==sha256((root/name/'predictions.bbox.json').read_bytes()).hexdigest(),
                      'mismatched run '+name)
                if mode in modes:
                    check(done['reference_sha256']==original['predictions_sha256'] and
                          done['job']['source']==parent and records[name]['output']==pin and
                          records[name]['case']==mode and records[name]['code']==done['proof']['code'],
                          'changed candidate')
                val,draws = measure(root,name,gt,counts,common)
                for metric,x in scores(root,name,gt,counts,stamp).items():
                    if metric=='AP50':
                        check(np.allclose(x,draws['Novel_AP50'],atol=1.e-7,rtol=0.),'different AP50')
                    draws['Novel_'+metric] = x
                for field,group,m in [('small_hits','coco_small','match50'),('small_hits75','coco_small','match75'),
                                     ('u8_hits','u8','match50')]:
                    level = info['slices'][group]
                    val[field] = round(level['gt']*level[m]/100.)
                saved[mode][seed] = val,draws
                examples.append(dict(arm=family,case=mode,seed=seed,job=name,**val))
                print(name,round(val['Novel_AP_s'],4),flush=True)
        for left,right in contrasts(modes):
            out = effect(saved,{right:1,left:-1},len(tests))
            check(out and out['matched_seeds']==sorted(SEEDS),'missing pairs')
            key = right+'_minus_'+left
            outputs[family+'_'+key] = out
            for k,v in out['effect'].items():
                lo,hi = out['scene_intervals'].get(k,(None,None))
                summary.append(dict(arm=family,contrast=key,metric=k,delta=v['mean'],sd=v['sd'],low=lo,high=hi,
                           **{'s'+str(s):x for s,x in zip(out['matched_seeds'],v['per_seed'])}))
    table(root/('scale_'+panel+'_series.csv'),examples)
    table(root/('scale_'+panel+'_effects.csv'),summary)
    save(root/('scale_'+panel+'_effects.json'),dict(draws=2000,seed_role='4k continuation only',effects=outputs))
    print(len(examples),'measurements',len(outputs),'comparisons')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--panel',choices=list(PANELS),required=True)
    run(**vars(cli.parse_args()))
