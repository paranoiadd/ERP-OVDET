"""Keep both detector outputs, all matched boxes, the teacher vote, and the proposed slots fixed."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .teacher_confidence import CUTOFF, MODES, variants
    from .teacher_resolution_replay import (DEFAULT, archive, check, digest, inputs, predictions,
                                            read, scene_model, table)
except ImportError:
    from teacher_confidence import CUTOFF, MODES, variants
    from teacher_resolution_replay import (DEFAULT, archive, check, digest, inputs, predictions,
                                           read, scene_model, table)


def rescore(rows,cases):
    totals = Counter()
    outputs = {mode:list(rows) for mode in MODES}
    for i,indices,a,b,flags,source,w,h in cases:
        bank,stats = variants(a,b,flags,source,w,h)
        totals.update(stats)
        for index,old in zip(indices,bank['agree']):
            ref = rows[index]
            coords = old[2:].copy()
            coords[2:] -= coords[:2]
            check(i==ref['image_id'] and old[0]==ref['category_id'] and old[1]==ref['score']
                  and np.allclose(coords,ref['bbox'],atol=1.e-8,rtol=0.),'different original combination')
        for mode in MODES:
            for j,p in zip(indices,bank[mode][:,1]):
                if p!=rows[j]['score']:
                    outputs[mode][j] = dict(rows[j],score=float(p))
    return outputs,dict(totals)


def run(root,recipe,only=None,complete=False):
    cfg = read(recipe)
    base = read(recipe.with_name(cfg['sources']))
    jobs = cfg['arms']
    check(cfg['modes']==list(MODES) and (not only or set(only)<=set(jobs)) and
          len(set(jobs))==len(jobs) and not (only and complete),'incorrect controls')
    novel = set(scene_model(root/'edge_scene.json')['novel'])
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('teacher_confidence','teacher_confidence_replay','teacher_resolution',
                             'teacher_resolution_replay','scale_complement','fusion')})
    path = root/'teacher_confidence.csv'
    saved = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                idx = r['arm'],r['case']
                check(r['code']==code and idx not in saved and idx[0] in jobs and idx[1] in MODES,'study changed')
                saved[idx] = r
    for arm in only or jobs:
        name = 'tr_'+arm+'_agree'
        _,cases,proof,extra = inputs(root,base['jobs'][arm],novel)
        orig = read(root/name/'done.json')
        ref = read(root/name/'audit.json')
        check(all(orig['proof'][k]==v for k,v in proof.items()) and orig['extra_model']==extra and
              orig['external_teacher'],'changed detector')
        outputs,counts = rescore(predictions(root,name),cases)
        proof.update(code=code,cutoff=CUTOFF,counts=counts,reference=orig['predictions_sha256'])
        for mode in MODES:
            key = 'tc_'+arm+'_'+mode
            idx = arm,mode
            if idx in saved:
                r = saved[idx]
                check(r['job']==key and r['input']==digest(proof)
                      and r['output']==read(root/key/'audit.json')['predictions_sha256']
                      and outputs[mode]==predictions(root,key),'invalid comparison')
                continue
            info = archive(root,key,name,mode,'恢复学生分数 '+mode,outputs[mode],proof,
                           extra_model=extra,external=True)
            val = info['scores']
            check(info['boxes']==ref['boxes'] and val['Base_AP50']==ref['scores']['Base_AP50'],
                  'changed Base or output count')
            saved[idx] = dict(arm=arm,case=mode,job=key,clip=extra,**counts,
                   **{k:val[k] for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP','Novel_AP50','Base_AP50')},
                   input=digest(proof),output=info['predictions_sha256'],code=code)
            table(path,[saved[a,b] for a in jobs for b in MODES if (a,b) in saved])
            print(key,*(round(val[k],4) for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP')),flush=True)
    check(saved and (not complete or len(saved)==len(jobs)*len(MODES)),'missing alternatives')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'teacher_confidence.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
