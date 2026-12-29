"""Compare the zero-based detector path with independently archived one-based selections."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .admission_replay import (V2, by_image, check, detector_rows, digest, exported, input_record,
                                   load_models, load_table, read, specs, split_views, table, windows)
    from .prepare import DEFAULT, native_key, select
    from .student_prior import (PROFILES, SELECTION, check_common, load_prior, parent_key,
                                reconsider)
except ImportError:
    from admission_replay import (V2, by_image, check, detector_rows, digest, exported, input_record,
                                  load_models, load_table, read, specs, split_views, table, windows)
    from prepare import DEFAULT, native_key, select
    from student_prior import (PROFILES, SELECTION, check_common, load_prior, parent_key,
                               reconsider)


def convert(rows,delta):
    out = rows.copy()
    out[:,0] += delta
    return out


def replay(root,plan,images,categories,key,jobs,live):
    meta,_ = input_record(root,key,plan)
    native = native_key(plan[key]['source'])
    coarse,preds = input_record(root,native,plan)
    check(coarse['input_sha256']==meta['input_sha256'] and plan[native]['profile']=='native'
          and all(plan[native][k]==plan[key][k] for k in ('seed','source','config')),
          'wrong coarse detector')
    policy = PROFILES[plan[key]['profile']]
    shapes = specs(images,policy)
    geometry = {str(i):[s.geometry for s in values] for i,values in shapes.items()}
    packed = windows(root/key,meta,geometry)
    views = split_views(packed,shapes,categories)
    coarse_rows = by_image(preds)
    box,sha = load_models(root/'box_models.json')
    quality,other = load_table(root/'quality.json') if policy.scores else ({},None)
    check(meta['box_sha256']==sha and meta.get('calibration_sha256')==other,'wrong calibration')
    blank = np.empty((0,6))
    masks = {'sector_sha256':read(DEFAULT.parent/'admission.json')['sector']}
    for job in jobs:
        profile = job['profile']
        prior,proof = load_prior(profile,root,masks)
        mode = SELECTION[profile].mode
        check(PROFILES[profile]==policy,'wrong source views')
        out = []
        for im in images:
            i,w,h = im['id'],im['width'],im['height']
            detail = views if policy.has_middle(w,h) else views[-1:]
            raw = [convert(part.get(i,blank),-1) for part in (coarse_rows,*detail)]
            det = reconsider(profile,prior,raw,w,h,box['flat'],quality.get('repeat'),zero_based=True)
            out.extend(exported(i,convert(det,1)))
        out = detector_rows(out)
        name = 'ad_'+key+'_'+mode
        source = root/name
        if source.is_dir() or not live:
            record = read(source/'done.json')
            check(record['reference_sha256']==meta['predictions_sha256'] and record['local_replay']
                  and record['input_sha256']==meta['input_sha256'] and record['job']['profile']==mode
                  and record['proof']['sector_sha256']==proof['sector_sha256']
                  and record['proof']['native_sha256']==coarse['predictions_sha256']
                  and record['proof']['windows_sha256']==meta['windows_sha256']
                  and digest(out)==record['predictions_sha256']==read(source/'audit.json')['predictions_sha256']
                  ==sha256((source/'predictions.bbox.json').read_bytes()).hexdigest(),
                  'independent selection replay mismatch for '+name)
        if live:
            check(job['id'] in plan and plan[job['id']]==job,'missing live selection')
            actual,rows = input_record(root,job['id'],plan)
            check_common(meta,actual,key)
            check(rows==out and proof['sector_sha256']==actual['sector_sha256'] and
                  np.array_equal(packed,windows(root/job['id'],actual,geometry)),
                  'live selection differs from replay')
        print(key,job['id'],len(out),'predictions matched',flush=True)
        yield dict(job=job['id'],reference=key,native=native,method=mode,images=len(images),
                   rows=len(out),archived_selection=int(source.is_dir()),live=int(live),
                   reference_sha256=meta['predictions_sha256'],native_sha256=coarse['predictions_sha256'],
                   predictions_sha256=digest(out),windows_sha256=meta['windows_sha256'],**proof)


def run(root,recipe,live=False):
    plan = {x['id']:x for x in read(root/'plan.json')['queue']}
    manifest = read(V2/'annotations/val_full.json')
    images = manifest['images']
    cats = [k['id'] for k in manifest['categories']]
    check(len(images)==1228 and cats==list(range(1,72)),'different validation split')
    groups = defaultdict(list)
    for job in select(read(recipe)):
        if job['profile'] in SELECTION and (not live or job['id'] in plan):
            groups[parent_key(job,plan.values())].append(job)
    rows = [row for k,jobs in groups.items() for row in replay(root,plan,images,cats,k,jobs,live)]
    check(rows,'no selections')
    table(root/('selection_live.csv' if live else 'selection_verify.csv'),rows)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'selection_views.json')
    cli.add_argument('--live',action='store_true',help='also require independent detector output for submitted ids')
    run(**vars(cli.parse_args()))
