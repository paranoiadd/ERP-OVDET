"""Source-controlled replay of dual-detector agreement, with an explicit teacher-only arm."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .anchor import POLICIES, combine, view_votes
    from .audit import V2, check, read, table
    from .consensus import pairs
    from .cross_model import EVAL_TEACHER
    from .cross_replay import expert, export
    from .fusion import EXPERT, by_image, coco_rows
    from .nested_replay import digest, score
    from .prepare import DEFAULT, native_key
    from .sector_prior import load_table
    from .sector_replay import input_record
except ImportError:
    from anchor import POLICIES, combine, view_votes
    from audit import V2, check, read, table
    from consensus import pairs
    from cross_model import EVAL_TEACHER
    from cross_replay import expert, export
    from fusion import EXPERT, by_image, coco_rows
    from nested_replay import digest, score
    from prepare import DEFAULT, native_key
    from sector_prior import load_table
    from sector_replay import input_record


def inputs(root,plan,key,teacher,votes,images):
    meta,rows = input_record(root,key,plan)
    native = native_key(plan[key]['source'])
    coarse,wide = input_record(root,native,plan)
    check(meta['input_sha256']==coarse['input_sha256'] and plan[native]['profile']=='native'
          and all(plan[key][k]==plan[native][k] for k in ('seed','source','config')),
          'native input mismatch')
    left,whole = by_image(rows),by_image(wide)
    data = []
    empty = np.empty((0,6))
    for im in images:
        i = im['id']
        a,b = left.get(i,empty),teacher.get(i,empty)
        data.append((i,im['width'],im['height'],a,b,whole.get(i,empty),(pairs(a,b),{}),votes[i]))
    return meta,coarse,data


def predict(data,method,tables):
    rows = []
    for i,w,h,a,b,wide,evidence,flags in data:
        result = combine(a,b,wide,w,h,method,tables,evidence,flags)
        rows.extend(coco_rows(i,result))
    return rows


def run(root,recipe,panel,only=None,complete=False,recheck=False,export_methods=()):
    plan = {j['id']:j for j in read(root/'plan.json')['queue']}
    cfg = read(recipe)
    spec = cfg['panels'][panel]
    jobs,methods = spec['jobs'],spec['methods']
    check(len(jobs)==len(set(jobs)) and set(jobs)<=set(plan) and len(methods)==len(set(methods))
          and set(methods)<=set(POLICIES) and set(export_methods)<=set(methods)
          and (not only or set(only)<=set(jobs)) and not (only and complete)
          and cfg['teacher']==EVAL_TEACHER,'invalid anchor panel')
    tables = {k:load_table(root/'sector_prior.json',k,cfg['sector'])[0]
              for k in ('sector','global','shuffle')}
    manifest = read(V2/'annotations/val_full.json')
    images = [{k:im[k] for k in ('id','width','height','file_name')} for im in manifest['images']]
    teacher = expert(root,images,[c['name'] for c in manifest['categories']])
    observations = read(EXPERT)['predictions']
    votes = {im['id']:view_votes(teacher.get(im['id'],np.empty((0,6))),
                                 observations[im['file_name']]['detections']) for im in images}
    code = sha256()
    for k in ('anchor','anchor_replay','cross_model','cross_replay','consensus','sector_prior','fusion'):
        code.update(Path(__file__).with_name(k+'.py').read_bytes())
    stamp = code.hexdigest()
    path = root/('anchor_'+panel+'.csv')
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                name,method = row['job'],row['method']
                check(name in jobs and method in methods and (name,method) not in cache and
                      row['replay_sha256']==stamp and row['teacher_sha256']==EVAL_TEACHER and
                      row['sector_sha256']==cfg['sector'] and
                      row['student_sha256']==read(root/name/'audit.json')['predictions_sha256'] and
                      row['native_sha256']==read(root/native_key(plan[name]['source'])/'audit.json')['predictions_sha256'],
                      'anchor cache no longer matches')
                cache[name,method] = row
    for name in only or jobs:
        if not all((root/k/'audit.json').is_file() for k in (name,native_key(plan[name]['source']))):
            check(not (only or complete),'missing input '+name)
            continue
        todo = [m for m in methods if recheck or (name,m) not in cache or m in export_methods]
        if not todo:
            continue
        source,native,data = inputs(root,plan,name,teacher,votes,images)
        check(source['predictions_sha256']==read(root/name/'audit.json')['predictions_sha256'] and
              native['predictions_sha256']==read(root/native_key(plan[name]['source'])/'audit.json')['predictions_sha256'],
              'unmatched anchor input')
        for method in todo:
            key = name,method
            policy = POLICIES[method]
            rows = predict(data,method,tables)
            sha = digest(rows)
            check(key not in cache or cache[key]['predictions_sha256']==sha,'inconsistent anchor output')
            if method=='teacher':
                check(sha==read(root/'x_teacher/audit.json')['predictions_sha256'],'failed teacher control')
            control = root/('dual_'+name+'_anchor')/'audit.json'
            if method=='anchor' and control.is_file():
                check(sha==read(control)['predictions_sha256'],'unmatched paired model')
            metrics = score(rows)
            if policy.guard:
                check(metrics['Base_AP50']==read(root/name/'audit.json')['scores']['Base_AP50'],'Base altered')
            student_cost = ('none' if method in ('teacher','teacher_self') else
                            'native' if method=='teacher_scene' else 'all')
            if method in export_methods:
                out = 'ax_'+name+'_'+method
                check(len(out)<=45 and out not in plan,'invalid output')
                job = dict(source=name,config='external_world',seed=plan[name]['seed'],profile=method,
                           description=name+' 与外部教师的视角互证，'+method,student_cost=student_cost,
                           reference_sha256=source['predictions_sha256'],native_sha256=native['predictions_sha256'],
                           teacher_sha256=EVAL_TEACHER,replay_sha256=stamp,sector_sha256=cfg['sector'] if policy.prior else '')
                export(root,out,job,sha,rows)
            print(name,method,*(round(metrics[k],4) for k in ('AP_s','common_AP_s','AP50_s','Novel_AP50','Novel_AP','Base_AP50')),
                  metrics['tp122'],metrics['tp614'],flush=True)
            cache[key] = dict(job=name,method=method,**metrics,boxes=len(rows),teacher_forwards=len(images)*3,
                              student_cost=student_cost,base_preserved=int(policy.guard),
                              student_sha256=source['predictions_sha256'],native_sha256=native['predictions_sha256'],
                              teacher_sha256=EVAL_TEACHER,sector_sha256=cfg['sector'],
                              predictions_sha256=sha,replay_sha256=stamp)
            table(path,[cache[n,m] for n in jobs for m in methods if (n,m) in cache])
    check(cache and (not complete or len(cache)==len(jobs)*len(methods)),'incomplete anchor results')
    print(panel,len(cache),'anchor results')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'anchor_views.json')
    cli.add_argument('--panel',choices=('main','transfer','seeds'),default='main')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    cli.add_argument('--export-methods',nargs='+',choices=tuple(POLICIES),default=())
    run(**vars(cli.parse_args()))
