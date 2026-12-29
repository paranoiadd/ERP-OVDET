"""Keep the existing detector weights, label slots and Base outputs when testing resolution-aware recovery."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .bag_geometry import DEFAULT, archive, by_image, check, digest, predictions, read, scene_model, table
    from .scale_complement_replay import EMPTY, row
    from .teacher_resolution import POLICY, PARAMS, combine
except ImportError:
    from bag_geometry import DEFAULT, archive, by_image, check, digest, predictions, read, scene_model, table
    from scale_complement_replay import EMPTY, row
    from teacher_resolution import POLICY, PARAMS, combine


def sources(before,after,student,teacher,novel):
    index = defaultdict(list)
    for tag,src in enumerate((student,teacher)):
        for item in src:
            if item['category_id'] in novel:
                index[item['image_id'],item['category_id']].append((tag,item))
    slots = defaultdict(list)
    check(len(before)==len(after),'inconsistent detector exports')
    for j,(a,b) in enumerate(zip(before,after)):
        check(all(a[k]==b[k] for k in ('image_id','category_id','score')),'different ordering')
        if a['category_id'] not in novel:
            check(a==b,'changed Base detection')
            continue
        parents = [(tag,r['score']) for tag,r in index[a['image_id'],a['category_id']]
                   if all(abs(x-y)<1.e-7 for x,y in zip(a['bbox'],r['bbox']))]
        check(len(parents)==1,'ambiguous box origin')
        tag,s = parents[0]
        slots[a['image_id']].append((j,tag,s))
    return slots


def inputs(root,pair,novel):
    key,other = pair['dual'],pair['student']
    done = read(root/key/'done.json')
    link = done['proof']
    origin = link['inputs']
    src = origin['student']
    check(origin['teacher']=='x_teacher' and done['external_teacher'],'incorrect base model')
    raw = read(root/src/'done.json')
    alt = read(root/other/'done.json')
    check(not alt['external_teacher'] and not alt['extra_model'] and
          raw['input_sha256']==alt['input_sha256'] and raw['job']['seed']==alt['job']['seed'],
          'student weights changed')
    for model,name in origin.items():
        check(read(root/name/'done.json')['predictions_sha256']==link['source_sha256'][model],
              'different source')
    parent = done['job']['source']
    before = predictions(root,parent)
    rows = predictions(root,key)
    check(done['reference_sha256']==read(root/parent/'done.json')['predictions_sha256'],
          'inconsistent parent')
    slots = sources(before,rows,predictions(root,src),predictions(root,origin['teacher']),novel)
    left = by_image([r for r in rows if r['category_id'] in novel])
    right = by_image([r for r in predictions(root,other) if r['category_id'] in novel])
    sizes = {im['id']:(im['width'],im['height']) for im in read(root/'panorama_images.json')}
    cases = []
    for i,items in slots.items():
        ids,teacher,scores = zip(*items)
        cases.append((i,ids,left[i],right.get(i,EMPTY),np.asarray(teacher,bool),np.asarray(scores,float),*sizes[i]))
    proof = dict(inputs=pair,raw=link['source_sha256'],parent=done['predictions_sha256'],
                 before=done['reference_sha256'],student=alt['predictions_sha256'],
                 checkpoint=alt['input_sha256'],extra_views=other.startswith('sc_'))
    return rows,cases,proof,done['extra_model']


def process(rows,cases,mode,novel):
    out,totals = list(rows),Counter()
    for i,ids,a,b,teachers,scores,w,h in cases:
        det,stats = combine(a,b,teachers,scores,w,h,mode)
        check(len(det)==len(ids) and all(c in novel for c in det[:,0]),'budget or vocabulary changed')
        totals.update(stats)
        totals['teacher_slots'] += int(teachers.sum())
        totals['student_slots'] += int((~teachers).sum())
        for j,src,dst in zip(ids,a,det):
            if np.array_equal(src,dst):
                continue
            out[j] = row(i,dst)
            if np.array_equal(src[2:],dst[2:]):
                out[j]['bbox'] = rows[j]['bbox']
    return out,dict(totals)


def run(root,recipe,panel,only=None,complete=False):
    cfg = read(recipe)
    group = cfg['panels'][panel]
    jobs,modes = group['jobs'],group['modes']
    check(set(modes)<=set(POLICY) and (not only or set(only)<=set(jobs)) and not(only and complete),
          'invalid experiment')
    novel = set(scene_model(root/'edge_scene.json')['novel'])
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('teacher_resolution','teacher_resolution_replay','scale_complement',
                             'scale_complement_replay','fusion')})
    path = root/('teacher_resolution_'+panel+'.csv')
    seen = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for record in csv.DictReader(f):
                idx = record['arm'],record['mode']
                check(idx not in seen and idx[0] in jobs and idx[1] in modes and record['code']==code,
                      'inconsistent previous study')
                seen[idx] = record
    for arm in only or jobs:
        spec = cfg['jobs'][arm]
        parent = spec['dual']
        rows,cases,proof,clip = inputs(root,spec,novel)
        proof.update(code=code,params=PARAMS)
        baseline = read(root/parent/'audit.json')
        for mode in modes:
            key = parent if mode=='identity' else 'tr_'+arm+'_'+mode
            idx = arm,mode
            if idx in seen:
                rec = seen[idx]
                check(rec['inputs']==digest(proof) and rec['job']==key and
                      rec['output']==read(root/key/'audit.json')['predictions_sha256']
                      ==sha256((root/key/'predictions.bbox.json').read_bytes()).hexdigest(),'result changed')
                continue
            revised,counts = process(rows,cases,mode,novel)
            if mode=='identity':
                check(rows==revised,'unaltered control differs')
                info = baseline
            else:
                info = archive(root,key,parent,mode,'教师分辨率与学生候选重排 '+mode,revised,
                               dict(proof,counts=counts),extra_model=clip,external=True)
            val,slices = info['scores'],info['slices']
            check(info['boxes']==baseline['boxes'] and val['Base_AP50']==baseline['scores']['Base_AP50'],
                  'changed Base score or number of boxes')
            hits = {k:round(slices[g]['gt']*slices[g][m]/100.) for k,g,m in
                    [('small_hits','coco_small','match50'),('small_hits75','coco_small','match75'),
                     ('u8_hits','u8','match50')]}
            record = dict(arm=arm,mode=mode,job=key,parent=parent,clip=clip,extra_views=int(proof['extra_views']),
                          **{k:val[k] for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP50','Novel_AP',
                                              'Novel_AP75','Base_AP50')},**hits,**counts,
                          code=code,inputs=digest(proof),output=info['predictions_sha256'])
            seen[idx] = record
            table(path,[seen[a,b] for a in jobs for b in modes if (a,b) in seen])
            print(key,*(round(record[k],4) for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP','u8_hits')),flush=True)
    check(seen and (not complete or len(seen)==len(jobs)*len(modes)),'incomplete study')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'teacher_resolution.json')
    cli.add_argument('--panel',choices=('main','transfer','four'),default='main')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
