"""Paired evaluations at additional test-time cost. Distinguish rotating anchors from independent seeds."""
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


def design(root,panel):
    path = root/('student_peers.csv' if panel=='peers' else 'visual_scale.csv')
    with path.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if panel=='peers':
        modes = ('scores','positions','both','proposals')
        goals = {family+'_'+m for family in ('seeds','recipes') for m in modes}
        refs = [('original',key) for key in sorted(goals)]
        for family in ('seeds','recipes'):
            refs.extend([(family+'_'+m,family+'_both') for m in ('scores','positions')])
            refs.append((family+'_both',family+'_proposals'))
        refs.append(('seeds_proposals','recipes_proposals'))
        check(len(rows)==24,'missing peers')
        names = {(r['arm'].split('_')[0]+'_'+r['case'],int(r['arm'].split('_')[1])):
                 (r['job'],r['reference'],r['output']) for r in rows}
    else:
        goals = {'tangent','joint','joint50','base','proxy'}
        refs = [('original',key) for key in sorted(goals)]
        refs.extend(('tangent',key) for key in sorted(goals-{'tangent'}))
        refs.append(('joint','joint50'))
        names = {}
        for r in rows:
            method,source = r['method'],r['job']
            if method not in goals or not source.startswith('sc_rb_tight_'):
                continue
            seed = read(root/source/'done.json')['job']['seed']
            name = 'vq_'+source+'_'+method
            check((method,seed) not in names,'duplicate verifier trial')
            names[method,seed] = name,source,r['predictions_sha256']
    check(set(names)=={(key,seed) for key in goals for seed in SEEDS},'incomplete additional models')
    return names,refs


def run(root,panel):
    names,contrasts = design(root,panel)
    gt = annotation('novel')
    tests,counts = resample(gt,2000,'scene')
    stamp = sha256(b''.join(Path(__file__).with_name(k+'.py').read_bytes() for k in
                            ('audit','paired','edge_effects'))+counts.tobytes()+str(gt.dataset).encode()).hexdigest()
    _,meta,_ = classes(gt)
    common = np.array([bool(r['supported']) for r in meta.values() if r['small_gt']])
    examples,summary,outputs = [],[],{}
    saved = defaultdict(dict)
    for seed in SEEDS:
        source = 'sc_rb_tight'+('' if seed==3407 else '_'+str(seed))+'_boxes'
        control = read(root/source/'done.json')
        names['original',seed] = source,source,control['predictions_sha256']
    for (mode,seed),(key,source,pin) in names.items():
        info = read(root/key/'audit.json')
        done = read(root/key/'done.json')
        ref = read(root/source/'done.json')
        parent = 'sc_rb_tight'+('' if seed==3407 else '_'+str(seed))+'_boxes'
        check(parent==source and not done['external_teacher'] and done['job']['seed']==seed
              and done['input_sha256']==ref['input_sha256'] and done['boxes']==ref['boxes']
              and info['predictions_sha256']==done['predictions_sha256']==pin
              and sha256((root/key/'predictions.bbox.json').read_bytes()).hexdigest()==pin,'different run '+key)
        if mode!='original':
            check(done['job']['source']==source and done['reference_sha256']==ref['predictions_sha256']
                  and done['extra_model']==('two additional student checkpoints' if panel=='peers' else 'CLIP ViT-B/32'),
                  'incorrect dependency')
        val,draws = measure(root,key,gt,counts,common)
        for metric,x in scores(root,key,gt,counts,stamp).items():
            if metric=='AP50':
                check(np.allclose(x,draws['Novel_AP50'],atol=1.e-7,rtol=0.),'different AP50')
            draws['Novel_'+metric] = x
        for field,group,m in [('small_hits','coco_small','match50'),('small_hits75','coco_small','match75'),
                              ('u8_hits','u8','match50')]:
            level = info['slices'][group]
            val[field] = round(level['gt']*level[m]/100.)
        saved[mode][seed] = val,draws
        examples.append(dict(arm=panel,case=mode,seed=seed,job=key,**val))
        print(key,round(val['Novel_AP_s'],4),round(val['Novel_AP'],4),flush=True)
    for left,right in contrasts:
        out = effect(saved,{right:1,left:-1},len(tests))
        check(out and out['matched_seeds']==sorted(SEEDS),'missing pairs')
        name = right+'_minus_'+left
        outputs[name] = out
        for k,v in out['effect'].items():
            lo,hi = out['scene_intervals'].get(k,(None,None))
            summary.append(dict(arm=panel,contrast=name,metric=k,delta=v['mean'],sd=v['sd'],low=lo,high=hi,
                          **{'s'+str(s):x for s,x in zip(out['matched_seeds'],v['per_seed'])}))
    table(root/('models_'+panel+'_series.csv'),examples)
    table(root/('models_'+panel+'_effects.csv'),summary)
    note = ('seeds_* rotates the primary detector in the same trio. recipes_* pairs different continuations at the same seed.'
            if panel=='peers' else 'Frozen CLIP. Only student continuation seeds differ.')
    save(root/('models_'+panel+'_effects.json'),dict(draws=2000,seed_role=note,effects=outputs))
    print(len(examples),'measurements',len(outputs),'contrasts')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--panel',choices=['peers','visual'],required=True)
    run(**vars(cli.parse_args()))
