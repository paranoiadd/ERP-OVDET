"""Report higher-cost student ensembles separately from one-student and external-teacher trials."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .scale_complement_replay import (DEFAULT, EMPTY, archive, by_image, check, digest, predictions,
                                          read, row, table)
    from .student_peers import CASES, PARAMS, evaluate
except ImportError:
    from scale_complement_replay import (DEFAULT, EMPTY, archive, by_image, check, digest, predictions,
                                         read, row, table)
    from student_peers import CASES, PARAMS, evaluate


def verify(root,key,group):
    check(len(group)==len(set(group))==3,'exactly three different students are required')
    models = [read(root/s/'done.json') for s in group]
    seeds = [m['job']['seed'] for m in models]
    ckpts = [m['input_sha256'] for m in models]
    refs = [m['predictions_sha256'] for m in models]
    check(len(set(ckpts))==len(set(refs))==3 and all(not m['extra_model'] and not m['external_teacher']
          and m['job']['profile']=='boxes' and m['proof']['new_views']==1510 for m in models),
          'wrong number of weights, detectors or detail views')
    arm,seed = key.split('_')
    check(str(seeds[0])==seed and arm in ('recipes','seeds'),'unknown anchor')
    families = ['rb_tight']*3 if arm=='seeds' else ['rb_tight','rb_context','student']
    expected = ['sc_'+family+('' if s==3407 else '_'+str(s))+'_boxes' for family,s in zip(families,seeds)]
    check(group==expected and (sorted(seeds)==[3407,3408,3409] if arm=='seeds' else len(set(seeds))==1),
          'wrong ensemble membership')
    return dict(inputs=group,hashes=refs,checkpoints=ckpts,seeds=seeds,params=PARAMS)


def process(sources,shapes,novel):
    originals = sources[0]
    results = {m:list(originals) for m in CASES}
    slots = defaultdict(list)
    for index,r in enumerate(originals):
        if r['category_id'] in novel:
            slots[r['image_id']].append(index)
    arrays = [by_image([r for r in stream if r['category_id'] in novel]) for stream in sources]
    totals = Counter()
    for i,loc in slots.items():
        w,h = shapes[i]
        head,a,b = [x.get(i,EMPTY) for x in arrays]
        values,counts = evaluate(head,a,b,w,h)
        totals.update(counts)
        for method,items in values.items():
            check(len(items)==len(loc),'different output count')
            for j,new,old in zip(loc,items,head):
                if not np.array_equal(new,old):
                    item = row(i,new)
                    if np.array_equal(old[2:],new[2:]):
                        item['bbox'] = originals[j]['bbox']
                    results[method][j] = item
    return results,dict(totals)


def run(root,recipe,only=None,complete=False):
    cfg = read(recipe)
    jobs = cfg['arms']
    check(cfg['modes']==list(CASES) and not(only and complete) and (not only or set(only)<=set(jobs)),
          'invalid ensemble cases')
    shapes = {im['id']:(im['width'],im['height']) for im in read(root/'panorama_images.json')}
    novel = set(read(root/'edge_scene.json')['novel'])
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest() for k in
                   ('student_peers','peer_replay','scale_complement','fusion')})
    path = root/'student_peers.csv'
    saved = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                idx = r['arm'],r['case']
                check(r['code']==code and idx not in saved and idx[0] in jobs and idx[1] in CASES,'study changed')
                saved[idx] = r
    for name in only or jobs:
        group = jobs[name]
        proof = verify(root,name,group)
        parent = group[0]
        ref = read(root/parent/'audit.json')
        variants,totals = process([predictions(root,k) for k in group],shapes,novel)
        proof.update(code=code,counts=totals)
        for mode in CASES:
            key = 'peer_'+name+'_'+mode
            idx = name,mode
            if idx in saved:
                rec = saved[idx]
                check(rec['input']==digest(proof) and rec['output']==read(root/key/'audit.json')['predictions_sha256']
                      and variants[mode]==predictions(root,key),'incorrect archive')
                continue
            info = archive(root,key,parent,mode,'三学生推理 '+mode,variants[mode],proof,
                           extra_model='two additional student checkpoints',external=False)
            val = info['scores']
            check(info['boxes']==ref['boxes'] and val['Base_AP50']==ref['scores']['Base_AP50'],
                  'changed Base output or available slots')
            hits = {k:round(info['slices'][g]['gt']*info['slices'][g][point]/100.) for k,g,point in
                   [('small_hits','coco_small','match50'),('small_hits75','coco_small','match75'),
                    ('u8_hits','u8','match50')]}
            saved[idx] = dict(arm=name,case=mode,job=key,reference=parent,forwards=3*4912,**totals,**hits,
                  **{k:val[k] for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP50','Novel_AP','Base_AP50')},
                  input=digest(proof),output=info['predictions_sha256'],code=code)
            table(path,[saved[a,b] for a in jobs for b in CASES if (a,b) in saved])
            print(key,*(round(val[k],4) for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP')),flush=True)
    check(saved and (not complete or len(saved)==len(jobs)*len(CASES)),'missing ensemble tests')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'student_peers.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
