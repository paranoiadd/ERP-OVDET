"""Verify each live student prior exactly against an independent, uncalibrated detector run."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .audit import V2, check, read, table
    from .nested_replay import digest
    from .prepare import native_key
    from .sector_replay import apply, input_record
    from .student_prior import PRIOR, PROFILES, check_common, load_prior, parent_key
except ImportError:
    from audit import V2, check, read, table
    from nested_replay import digest
    from prepare import native_key
    from sector_replay import apply, input_record
    from student_prior import PRIOR, PROFILES, check_common, load_prior, parent_key


def exported(rows):
    # MMDetection converts just the new scores to float32. The original boxes were
    # already serialized after xyxy float32 rounding by the uncalibrated endpoint.
    return [dict(r,score=float(np.float32(r['score']))) for r in rows]


def screen(root,recipe):
    out = {}
    for name,key,pin in [('sector_results','jobs','table_sha256'),
                         ('sector_size_results','size_jobs','size_sha256')]:
        path = root/(name+'.csv')
        if not path.is_file():
            continue
        with path.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                k = row['job'],row['mode']
                check(k not in out and k[0] in recipe[key] and row['table_sha256']==recipe[pin],
                      'duplicate or unpinned calibration screen')
                out[k] = row
    return out


def windows(folder,meta,geometry):
    check(read(folder/'timing.json')['choices']==geometry and
          meta['windows']==sum(map(len,geometry.values())), 'wrong view selection for '+folder.name)
    path = folder/'windows.npz'
    check(sha256(path.read_bytes()).hexdigest()==meta['windows_sha256'],'invalid window digest')
    with np.load(path,allow_pickle=False) as cache:
        rows = cache['rows']
    check(rows.ndim==2 and rows.shape[1]==8 and np.isfinite(rows).all(),'malformed window record')
    return rows


def verify(root,images,plan,job,cache,recipe,complete):
    key = job['id']
    profile = job['profile']
    policy, mode = PROFILES[profile], PRIOR[profile].mode
    original = parent_key(job,plan.values())
    coarse = native_key(job['source'])
    parent, rows = input_record(root,original,plan)
    native, anchors = input_record(root,coarse,plan)
    meta, deployed = input_record(root,key,plan)
    check_common(parent,meta,original)
    check(native['job']['profile']=='native' and native['input_sha256']==meta['input_sha256']
          and native['job']['source']==job['source'] and native['job']['seed']==job['seed'],
          'independent native pass mismatched')
    geometry = {str(im['id']):[s.geometry for s in policy.specs(im['width'],im['height'])] for im in images}
    a = windows(root/original,parent,geometry)
    b = windows(root/key,meta,geometry)
    check(a.dtype==b.dtype and np.array_equal(a,b),'different pre-fusion windows')
    proof = {k:meta[k] for k in ('sector_sha256','sector_size_sha256') if k in meta}
    model,_ = load_prior(profile,root,proof)
    size = 'sector_size_sha256' in proof
    check(proof['sector_sha256']==recipe['table_sha256'] and
          (not size or proof['sector_size_sha256']==recipe['size_sha256']),'wrong pretrained prior')
    raw = apply(images,rows,anchors,model)
    replay = exported(raw)
    check(replay==deployed and len(rows)==len(deployed),'live output differs from rounded CPU replay')
    scores = read(root/key/'audit.json')['scores']
    control = read(root/original/'audit.json')['scores']
    check(scores['Base_AP50']==control['Base_AP50'] and scores['Base_AP']==control['Base_AP'],
          'base class predictions changed')
    prior = cache.get((original,mode))
    check(prior or not complete or original not in recipe['size_jobs' if size else 'jobs'],
          'missing pre-recorded calibration results')
    sha = digest(raw)
    differences = {}
    for metric in ('AP_s','AP50_s','Novel_AP50','Novel_AP'):
        measured = scores['Novel_'+metric if metric.startswith('AP') else metric]
        differences['round_delta_'+metric] = measured-float(prior[metric]) if prior else ''
    if prior:
        check(prior['source_sha256']==parent['predictions_sha256'] and
              prior['native_sha256']==native['predictions_sha256'] and
              prior['input_sha256']==meta['input_sha256'] and prior['output_sha256']==sha,
              'earlier recorded CPU replay disagrees')
    changed = sum(x['score']!=y['score'] for x,y in zip(rows,replay))
    print(key,mode,'matches',len(replay),'rows and',len(b),'detail detections,',changed,'rescored',
          'previous screen',bool(prior),flush=True)
    return dict(job=key,reference=original,native=coarse,mode=mode,
                observations=meta['windows']+len(images),detail_detections=len(b),boxes=len(rows),
                changed=changed,screen_checked=int(bool(prior)),**differences,
                input_sha256=meta['input_sha256'],sector_sha256=proof['sector_sha256'],
                sector_size_sha256=proof.get('sector_size_sha256',''),unrounded_sha256=sha,
                reference_sha256=parent['predictions_sha256'],predictions_sha256=meta['predictions_sha256'])


def run(root,recipe,complete=False,only=None):
    recipe = read(recipe)
    plan = {j['id']:j for j in read(root/'plan.json')['queue']}
    jobs = {k:j for k,j in plan.items() if j['profile'] in PRIOR}
    check(jobs and (not only or only in jobs),'unknown calibration experiment')
    images = [{k:im[k] for k in ('id','width','height')}
              for im in read(V2/'annotations/val_full.json')['images']]
    cache = screen(root,recipe)
    path = root/'prior_verify.csv'
    results = {}
    if only and path.exists():
        with path.open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                check(row['job'] in jobs and row['job'] not in results,'unexpected cached prior')
                results[row['job']] = row
    for key,job in jobs.items():
        if only and only!=key:
            continue
        if not (root/key/'audit.json').exists():
            check(not only and not complete,'missing live calibration '+key)
            continue
        results[key] = verify(root,images,plan,job,cache,recipe,complete)
    check(results and (not complete or set(results)==set(jobs)),'missing prior results')
    table(path,[results[k] for k in jobs if k in results])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=Path('configs/baron/ov_erp/tiny/sector.json'))
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument('--only')
    flags.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
