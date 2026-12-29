"""Inference-only YOLO-World + student fusion. Deliberately separate from student results."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import V2, check, one, read, save, table
    from .cross_model import EVAL_TEACHER, SETTINGS, TRAIN_TEACHER, load_model, mix, prepare
    from .fit_cross_model import TRAIN_BOXES
    from .fusion import EXPERT, IMAGES, by_image, coco_rows, load_source
    from .nested_replay import digest, score
    from .prepare import DEFAULT, native_key
    from .sector_prior import load_table
    from .sector_replay import input_record
except ImportError:
    from audit import V2, check, one, read, save, table
    from cross_model import EVAL_TEACHER, SETTINGS, TRAIN_TEACHER, load_model, mix, prepare
    from fit_cross_model import TRAIN_BOXES
    from fusion import EXPERT, IMAGES, by_image, coco_rows, load_source
    from nested_replay import digest, score
    from prepare import DEFAULT, native_key
    from sector_prior import load_table
    from sector_replay import input_record


def expert(root,images,classes):
    """Check image-level identity, prompt mapping, model and both inference programs."""
    cache = EXPERT.read_bytes()
    train = TRAIN_BOXES.read_bytes()
    check(sha256(cache).hexdigest()==EVAL_TEACHER and sha256(train).hexdigest()==TRAIN_TEACHER,
          'unexpected training or evaluation observations')
    a,b = json.loads(train)['info'],json.loads(cache)
    info = b['info']
    check(info['role']=='inference_only' and all(info[k]==a[k] for k in (
          'teacher','prompts','tokenizer','config_sha256','checkpoint_sha256','size','score_min'))
          and info['inference_sha256']==a['script_sha256'] and info['vocabulary']==classes,
          'inconsistent teacher inference settings')
    code = Path(__file__).resolve().parents[1]
    for f,k in (('cache_erp_world_eval','script_sha256'),('build_erp_world_teacher','inference_sha256')):
        check(sha256((code/(f+'.py')).read_bytes()).hexdigest()==info[k],'changed teacher program')
    observations = b['predictions']
    check(len(observations)==len(images)==1228 and set(observations)=={im['file_name'] for im in images},
          'missing teacher image')
    for im in images:
        key = im['file_name']
        check(Path(key).name==key and sha256((IMAGES/key).read_bytes()).hexdigest()==observations[key]['image_sha256'],
              'different validation image '+key)
    boxes,_ = load_source(root,'expert',images)
    restored = [r for im in images for r in coco_rows(im['id'],boxes.get(im['id'],np.empty((0,6))))]
    check(digest(restored)==read(root/'x_teacher/audit.json')['predictions_sha256'],
          'teacher-only output changed')
    return boxes


def export(root,key,job,sha,rows):
    folder = root/key
    info = dict(job=job,external_teacher=True,predictions_sha256=sha,boxes=len(rows))
    body = json.dumps(rows,separators=(',',':'),allow_nan=False).encode()
    check(sha256(body).hexdigest()==sha,'prediction digest')
    target = folder/'predictions.bbox.json'
    if folder.exists():
        check(not (folder/'run.json').exists() and target.read_bytes()==body and
              (not (folder/'done.json').exists() or read(folder/'done.json')==info),'changed expert output')
    else:
        folder.mkdir()
        save(target,body)
    if not (folder/'audit.json').is_file():
        one(root,folder,target,info)
    check(read(folder/'audit.json')['predictions_sha256']==sha,'stale expert audit')
    save(folder/'done.json',info)


def cache_views(root,plan,name,teacher,images,model):
    parent,raw = input_record(root,name,plan)
    source = native_key(plan[name]['source'])
    ref,coarse = input_record(root,source,plan)
    check(ref['input_sha256']==parent['input_sha256'] and plan[source]['profile']=='native'
          and all(plan[name][k]==plan[source][k] for k in ('seed','source','config')),
          'mismatched student native pass')
    check(parent['predictions_sha256']==read(root/name/'audit.json')['predictions_sha256'],
          'student audit changed')
    student = by_image(raw)
    anchors = by_image(coarse)
    empty = np.empty((0,6))
    records = []
    for im in images:
        i,w,h = im['id'], im['width'], im['height']
        left,right = student.get(i,empty),teacher.get(i,empty)
        evidence = prepare(left,right,w,h,model)
        records.append((i,w,h,left,right,anchors.get(i,empty),evidence))
    return parent,ref,records


def predict(records,method,model):
    settings = SETTINGS[method]
    out = []
    for i,w,h,a,b,coarse,evidence in records:
        det = mix(a,b,w,h,settings,model.novel,evidence)
        if settings.context:
            det = model.adjust(det,coarse,w,h)
        check(len(det)<=100,'over detection budget')
        if settings.novel_only:
            check(np.array_equal(det[~np.isin(det[:,0],model.novel)],a[~np.isin(a[:,0],model.novel)]),
                  'protected Base predictions changed')
        out.extend(coco_rows(i,det))
    return out


def run(root,recipe,panel,only=None,complete=False,recheck=False,export_methods=()):
    cfg = read(recipe)
    plan = {j['id']:j for j in read(root/'plan.json')['queue']}
    spec = cfg['panels'][panel]
    jobs,methods = spec['jobs'],spec['methods']
    check(len(jobs)==len(set(jobs)) and set(jobs)<=set(plan) and len(methods)==len(set(methods))
          and set(methods)<=set(SETTINGS) and set(export_methods)<=set(methods)
          and (not only or set(only)<=set(jobs)) and not (only and complete),'invalid model panel')
    trained = read(root/'cross_model.json')
    check(all(Path(k).name==k and sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()==v
              for k,v in trained['code'].items()),'different calibration program')
    model,_ = load_model(root/'cross_model.json',cfg['model'])
    context,_ = load_table(root/'sector_prior.json','sector',cfg['sector'])
    check(trained['excluded']==list(context.novel),'category split changed')
    manifest = read(V2/'annotations/val_full.json')
    images = [{k:im[k] for k in ('id','width','height','file_name')} for im in manifest['images']]
    teacher = expert(root,images,[c['name'] for c in manifest['categories']])
    paired = sha256(Path(__file__).read_bytes()).hexdigest()
    path = root/('cross_'+panel+'.csv')
    cache = {}
    if path.is_file():
        with path.open(encoding='utf-8-sig') as stream:
            for item in csv.DictReader(stream):
                name,method = item['job'],item['method']
                check(name in jobs and method in methods and (name,method) not in cache and
                      item['model_sha256']==cfg['model'] and item['sector_sha256']==cfg['sector'] and
                      item['teacher_sha256']==EVAL_TEACHER and item['replay_sha256']==paired and
                      item['student_sha256']==read(root/name/'audit.json')['predictions_sha256'],
                      'unmatched existing expert trials')
                cache[name,method] = item
    for name in only or jobs:
        if (not (root/name/'audit.json').exists() or
                not (root/native_key(plan[name]['source'])/'audit.json').exists()):
            check(not (complete or only),'missing '+name)
            continue
        todo = [m for m in methods if (name,m) not in cache or recheck or m in export_methods]
        if not todo:
            continue
        parent,ref,records = cache_views(root,plan,name,teacher,images,model)
        for method in todo:
            rows = predict(records,method,context)
            sha = digest(rows)
            if name=='n90' and method=='union':
                check(sha==read(root/'x_union/audit.json')['predictions_sha256'],'original union mismatch')
            key = name,method
            check(key not in cache or cache[key]['predictions_sha256']==sha,'different teacher blend')
            metrics = score(rows)
            if SETTINGS[method].novel_only:
                check(metrics['Base_AP50']==read(root/name/'audit.json')['scores']['Base_AP50'],'changed Base result')
            if method in export_methods:
                out = 'dual_'+name+'_'+method
                check(len(out)<=45 and out not in plan,'invalid output id')
                job = dict(source=name,profile=method,config='external_world',seed=plan[name]['seed'],
                           description=name+' 与 YOLO-World 联合推理，'+method,
                           reference_sha256=parent['predictions_sha256'],teacher_sha256=EVAL_TEACHER,
                           model_sha256=cfg['model'],sector_sha256=cfg['sector'] if SETTINGS[method].context else '')
                export(root,out,job,sha,rows)
            print(name,method,*(round(metrics[k],4) for k in ('AP_s','common_AP_s','AP50_s','Novel_AP50','Novel_AP','Base_AP50')),
                  metrics['tp122'],metrics['tp614'],flush=True)
            cache[key] = dict(job=name,method=method,**metrics,boxes=len(rows),teacher_forwards=3*len(images),
                              student_sha256=parent['predictions_sha256'],native_sha256=ref['predictions_sha256'],
                              teacher_sha256=EVAL_TEACHER,model_sha256=cfg['model'],sector_sha256=cfg['sector'],
                              uses_sector=int(SETTINGS[method].context),base_preserved=int(SETTINGS[method].novel_only),
                              predictions_sha256=sha,replay_sha256=paired)
            table(path,[cache[n,m] for n in jobs for m in methods if (n,m) in cache])
    check(cache and (not complete or len(cache)==len(jobs)*len(methods)),'incomplete evaluation')
    print(panel,len(cache),'cross-model results')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'cross_views.json')
    cli.add_argument('--panel',choices=('main','transfer'),default='main')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    cli.add_argument('--export-methods',nargs='+',choices=tuple(SETTINGS),default=())
    run(**vars(cli.parse_args()))
