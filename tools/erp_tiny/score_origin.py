"""Hold scores and detections fixed. Compare which score the localization features should consume."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .edge_controls import close_to
    from .geometry_replay import (V2, check, read, table, predictions, compare, measure, load,
        scene_model, context, observations, appearance, by_image, archive, digest, DEFAULT, STYLE,
        load_model, assignment, prepare, shift, RAY)
except ImportError:
    from edge_controls import close_to
    from geometry_replay import (V2, check, read, table, predictions, compare, measure, load,
        scene_model, context, observations, appearance, by_image, archive, digest, DEFAULT, STYLE,
        load_model, assignment, prepare, shift, RAY)


def detector_scores(obs):
    mapped = []
    for role,sel,det,x,d,w,h in obs:
        raw = det.copy()
        raw[:,1] = x[:,3]
        mapped.append((role,sel,raw,x,d,w,h))
    return mapped


def run(root,recipe,only=None,complete=False):
    cfg = read(recipe)
    grid = read(DEFAULT.parent/'geometry_records.json')['jobs']
    jobs = read(DEFAULT.parent/'ray_views.json')['jobs']
    check((not only or set(only)<=set(cfg['jobs'])) and not (complete and only),'unavailable comparison')
    model = load(root/'ray_model.json',RAY)
    style = load_model(root/'scene_style.json',STYLE)
    scene = scene_model(root/'edge_scene.json')
    images = read(V2/'annotations/val_full.json')['images']
    order = {im['id']:i for i,im in enumerate(images)}
    bands,signature = appearance(root,'val',images)
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('geometry_replay','score_origin','ray_replay')})
    novel = set(model['novel'])
    path = root/'score_origin.csv'
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                check(r['job'] in cfg['jobs'] and r['code_sha256']==code and r['job'] not in cache,
                      'unexpected score-source history')
                cache[r['job']] = r
    for key in only or cfg['jobs']:
        if not (root/key/'done.json').exists():
            check(not (only or complete),'missing endpoint '+key)
            continue
        spec = grid[key]
        job = jobs[spec['name']]
        parent,src = job['input'],job['origins']
        method = {'sphere':'teacher','own_sphere':'own'}.get(spec['method'],spec['method'])
        canonical = predictions(root,key)
        old = read(root/key/'done.json')
        if key in cache:
            check(old['predictions_sha256']==cache[key]['reference_sha256'],'changed reference')
            if int(cache[key]['n_changed']):
                check(read(root/('cf_'+key)/'audit.json')['predictions_sha256']==cache[key]['raw_sha256'],
                      'changed experiment')
            continue
        rows,obs,meta = observations(root,parent,src,novel,images)
        p = {}
        for kind,reference in src.items():
            grouped = by_image(predictions(root,reference))
            cues = np.stack([context(grouped.get(i,np.empty((0,6))),scene['base']) for i in order])
            for gate in ('joint','bands'):
                p[kind,gate] = assignment(kind,gate,bands,cues,scene,style)
        as_run = shift(rows,prepare(rows,obs,order),p,model,method)
        error = close_to(as_run,canonical)
        before = shift(rows,prepare(rows,detector_scores(obs),order),p,model,method)
        compare(rows,before,novel)
        delta = np.abs(np.asarray([r['bbox'] for r in before])-np.asarray([r['bbox'] for r in as_run])).max(1)
        n_changed = int((delta>=1.e-7).sum())
        a = measure(as_run,rows)
        b = measure(before,rows)
        if n_changed:
            info = archive(root,'cf_'+key,parent,method,'改用原始检测器的分数拟合位置 '+method,before,
                           dict(meta,appearance=signature,model=RAY,code=code,reference=key),
                           extra_model=meta['extra_model'],external='teacher' in src)
            h = info['predictions_sha256']
            check(abs(info['scores']['Novel_AP']-b['Novel_AP'])<1.e-7,'wrong alternate result')
        else:
            h = old['predictions_sha256']
            check(abs(a['Novel_AP']-b['Novel_AP'])<1.e-7,'same scores should reproduce')
        record = dict(job=key,source=parent,method=method,n_changed=n_changed,
                      max_error_px=error,max_change_px=float(delta.max()),
                      code_sha256=code,reference_sha256=old['predictions_sha256'],raw_sha256=h)
        for k in ('AP_s','AP50_s','Novel_AP50','Novel_AP','AP75','small_hits','small_hits75'):
            record['output_'+k] = a[k]
            record['detector_'+k] = b[k]
            record['delta_'+k] = b[k]-a[k]
        cache[key] = record
        print(key,n_changed,*(round(b[k]-a[k],4) for k in ('AP_s','Novel_AP50','Novel_AP')),flush=True)
        table(path,[cache[k] for k in cfg['jobs'] if k in cache])
    check(cache and (not complete or len(cache)==len(cfg['jobs'])),'incomplete study')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'score_origin.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
