"""Keep the selected boxes and full-budget teacher-free student fixed across confidence-gate comparisons."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .scale_complement_replay import (DEFAULT, archive, check, digest, predictions, read, table)
    from .scale_confidence_replay import variants
    from .scale_guard import BOUND, CASES, guard
except ImportError:
    from scale_complement_replay import (DEFAULT, archive, check, digest, predictions, read, table)
    from scale_confidence_replay import variants
    from scale_guard import BOUND, CASES, guard


def apply(streams,novel):
    targets = streams[0]
    slots = [i for i,x in enumerate(targets) if x['category_id'] in novel]
    values = []
    for rows in streams:
        check(len(rows)==len(targets),'different counts')
        for a,b in zip(targets,rows):
            check(a['image_id']==b['image_id'] and (a==b or a['category_id'] in novel
                  and b['category_id'] in novel),'Base or image changed')
        # All policies act affinely on endpoints, so the same interpolation applies to xywh.
        values.append(np.asarray([[rows[i]['category_id'],rows[i]['score'],*rows[i]['bbox']]
                                  for i in slots],float).reshape(-1,6))
    count = int((values[0][:,1]>=BOUND).sum())
    for mode in CASES:
        adjusted = guard(*values,mode)
        output = list(streams[-1])
        for j,item in zip(slots,adjusted):
            if mode=='protected' and targets[j]['score']>=BOUND:
                output[j] = targets[j]
            elif item.tolist()!=[output[j]['category_id'],output[j]['score'],*output[j]['bbox']]:
                output[j] = dict(output[j],score=float(item[1]),bbox=item[2:].tolist())
        if mode=='protected':
            check([r for r in targets if r['score']>BOUND]==[r for r in output if r['score']>BOUND],
                  'high-confidence predictions changed')
        yield mode,output,count


def run(root,recipe,only=None,complete=False):
    cfg = read(recipe)
    sources = read(recipe.with_name(cfg['sources']))
    jobs = list(variants(cfg))
    check(list(CASES)==cfg['cases'] and (not only or set(only)<=set(jobs)) and not(only and complete),
          'invalid evaluation')
    novel = set(read(root/'edge_scene.json')['novel'])
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('scale_guard','scale_guard_replay','scale_complement','scale_complement_replay')})
    path = root/'scale_guard.csv'
    saved = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                k = r['base'],r['case']
                check(k[0] in jobs and k[1] in CASES and k not in saved and r['code']==code,'changed evaluation')
                saved[k] = r
    for key in only or jobs:
        spec = sources['jobs'][key]
        names = [spec['head']]+['sc_'+key+'_'+k for k in ('repeat','joint','boxes')]
        original = read(root/names[0]/'done.json')
        ref = read(root/names[-1]/'audit.json')
        signature = {}
        for j,name in enumerate(names):
            obj = read(root/name/'done.json')
            check(obj['input_sha256']==original['input_sha256'] and obj['job']['seed']==original['job']['seed']
                  and (j==0 or obj['proof']['inputs']==spec and obj['job']['source']==names[0]) and
                  not obj['external_teacher'] and not obj['extra_model'],'different parent')
            signature[name] = obj['predictions_sha256']
        for mode,out,n in apply([predictions(root,k) for k in names],novel):
            idx = key,mode
            candidate = 'sg_'+key+'_'+mode
            proof = dict(code=code,cutoff=BOUND,inputs=signature,high=n)
            if idx in saved:
                r = saved[idx]
                check(r['job']==candidate and r['input']==digest(proof)
                      and r['output']==read(root/candidate/'audit.json')['predictions_sha256']
                      and out==predictions(root,candidate),'changed output')
                continue
            info = archive(root,candidate,names[-1],mode,'保留高分响应 '+mode,out,proof)
            val = info['scores']
            check(val['Base_AP50']==ref['scores']['Base_AP50'] and info['boxes']==ref['boxes'],'changed budget')
            saved[idx] = dict(base=key,case=mode,job=candidate,high=n,
                    **{k:val[k] for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP','Novel_AP50','Base_AP50')},
                    input=digest(proof),output=info['predictions_sha256'],code=code)
            table(path,[saved[a,b] for a in jobs for b in CASES if (a,b) in saved])
            print(candidate,n,*(round(val[k],4) for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP')),flush=True)
    check(saved and (not complete or len(saved)==len(jobs)*len(CASES)),'missing comparisons')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'scale_guard.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
