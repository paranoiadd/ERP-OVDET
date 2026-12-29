"""Replay the exact postprocessor on cached student observations, without a new GPU pass.

A cpu_p_* entry is a CPU-only reconstruction. A p_* entry, if available, is a
separate GPU evaluation. Validate both against detector-only predictions.
"""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import V2, check, one, read, save, table
    from .box_vote import load_models
    from .fusion import by_image
    from .joint_replay import exported
    from .nested import fuse
    from .nested_replay import digest, specs, split_views, score
    from .prepare import DEFAULT, native_key, select
    from .prior_verify import exported as rounded, screen, windows
    from .quality import load_table
    from .sector_replay import apply, input_record
    from .source_view_replay import detector_rows
    from .student_prior import PRIOR, PROFILES, adjust, check_common, load_prior, parent_key
except ImportError:
    from audit import V2, check, one, read, save, table
    from box_vote import load_models
    from fusion import by_image
    from joint_replay import exported
    from nested import fuse
    from nested_replay import digest, specs, split_views, score
    from prepare import DEFAULT, native_key, select
    from prior_verify import exported as rounded, screen, windows
    from quality import load_table
    from sector_replay import apply, input_record
    from source_view_replay import detector_rows
    from student_prior import PRIOR, PROFILES, adjust, check_common, load_prior, parent_key


def output_id(key):
    if not key.startswith('p_'):
        raise ValueError('expected a student prior experiment')
    return 'cpu_'+key


def to_labels(boxes,delta):
    x = boxes.copy()
    x[:,0] += delta
    return x


def restore(images,categories,base,meta,native,rows):
    """Reconstruct the detector before COCO export from independent raw views."""
    policy = PROFILES[meta['job']['profile']]
    shapes = specs(images,policy)
    choices = {str(k):[x.geometry for x in q] for k,q in shapes.items()}
    records = windows(base/meta['job']['id'],meta,choices)
    details = split_views(records,shapes,categories)
    box, box_sha = load_models(base/'box_models.json') if policy.boxes else ({},None)
    quality, calibration = load_table(base/'quality.json') if policy.scores else ({},None)
    check(meta.get('box_sha256')==box_sha and meta.get('calibration_sha256')==calibration,
          'parent used different calibration')
    anchors = by_image(native)
    empty = np.empty((0,6))
    before, merged = [], []
    for im in images:
        key, w, h = im['id'], im['width'], im['height']
        views = details if policy.has_middle(w,h) else details[-1:]
        raw = [to_labels(v.get(key,empty),-1) for v in (anchors,*views)]
        det = fuse(policy,raw,w,h,box.get('flat'),quality.get('repeat'))
        before.extend(exported(key,to_labels(det,1)))
        merged.append((key,w,h,det,raw[0]))
    check(before==rows,'original endpoint differs before rescoring')
    return merged


def classify(model,merged):
    revised = []
    for i,w,h,det,coarse in merged:
        new = adjust(model,det,coarse,w,h,zero_based=True)
        revised.extend(exported(i,to_labels(new,1)))
    return detector_rows(revised)


def archive(root,job,original,native,meta,coarse,proof,predictions):
    key = output_id(job['id'])
    folder = root/key
    raw = json.dumps(predictions,allow_nan=False,separators=(',',':')).encode()
    info = dict(job=dict(job,id=key,description='CPU 回放，'+job['description']),
                cpu_prior=True,reference=original,native=native,recipe_id=job['id'],
                native_sha256=coarse['predictions_sha256'],reference_sha256=meta['predictions_sha256'],
                input_sha256=meta['input_sha256'],windows=meta['windows'],windows_sha256=meta['windows_sha256'],
                predictions_sha256=sha256(raw).hexdigest(),**proof)
    for k in ('box_sha256','calibration_sha256'):
        if k in meta:
            info[k] = meta[k]
    check_common(meta,info,original)
    target = folder/'predictions.bbox.json'
    if folder.exists():
        check(not (folder/'run.json').exists() and target.read_bytes()==raw and
              (not (folder/'done.json').exists() or read(folder/'done.json')==info),'different cached predictions')
    else:
        folder.mkdir()
        save(target,raw)
    if not (folder/'audit.json').exists():
        one(root,folder,target,info)
    result = read(folder/'audit.json')
    check(result['predictions_sha256']==info['predictions_sha256'] and result['job']==info['job']
          and result['source']==info['input_sha256'],'changed prior record')
    save(folder/'done.json',info)
    return key,result,info


def assess(root,images,categories,plan,original,jobs,recipe,cache):
    meta,rows = input_record(root,original,plan)
    anchor = native_key(meta['job']['source'])
    coarse,native = input_record(root,anchor,plan)
    check(coarse['input_sha256']==meta['input_sha256'] and coarse['job']['profile']=='native'
          and all(coarse['job'][k]==meta['job'][k] for k in ('seed','source','config')),
          'native control must match the frozen nested model')
    merged = restore(images,categories,root,meta,native,rows)
    reference = read(root/original/'audit.json')
    check(reference['predictions_sha256']==meta['predictions_sha256'],'stale uncalibrated result')
    for job in jobs:
        item = PRIOR[job['profile']]
        model,proof = load_prior(job['profile'],root)
        check(proof['sector_sha256']==recipe['table_sha256'] and
              ('sector_size_sha256' not in proof or proof['sector_size_sha256']==recipe['size_sha256']),
              'changed calibration weights')
        from_raw = classify(model,merged)
        separate = apply(images,rows,native,model)
        check(from_raw==rounded(separate),'direct detector path and independent saved prediction path differ')
        unrounded = digest(separate)
        earlier = cache.get((original,item.mode))
        if earlier:
            check(unrounded==earlier['output_sha256'] and earlier['source_sha256']==meta['predictions_sha256']
                  and earlier['native_sha256']==coarse['predictions_sha256'],'different score screen')
        key,report,info = archive(root,job,original,anchor,meta,coarse,proof,from_raw)
        metrics = score(from_raw)
        for name in ('AP_s','AP50_s','Novel_AP','Novel_AP50','Base_AP50'):
            field = name if not name.startswith('AP') else 'Novel_'+name
            check(abs(report['scores'][field]-metrics[name])<1e-7,'score recomputation mismatch')
        for name in ('Base_AP','Base_AP50','Base_AP_s'):
            check(report['scores'][name]==reference['scores'][name],'changed Base metric')
        changed = sum(a['score']!=b['score'] for a,b in zip(rows,from_raw))
        hits = {k+'_hits':int(round(r['match50']*.01*r['gt'])) for k,r in report['slices'].items()
                if k in ('coco_small','lt16','u8')}
        print(key,original,item.mode,'rescored',changed,'of',len(rows),
              *(round(metrics[k],4) for k in ('Novel_AP50','Novel_AP','AP_s','common_AP_s')),
              metrics['tp122'],metrics['tp614'],flush=True)
        yield dict(job=key,reference=original,native=anchor,mode=item.mode,seed=job['seed'],
                   **metrics,**hits,boxes=len(rows),changed=changed,recorded_views=meta['windows']+len(images),
                   screen_checked=int(bool(earlier)),unrounded_sha256=unrounded,
                   predictions_sha256=info['predictions_sha256'],input_sha256=meta['input_sha256'],
                   reference_sha256=meta['predictions_sha256'],native_sha256=coarse['predictions_sha256'],
                   windows_sha256=meta['windows_sha256'],sector_sha256=proof['sector_sha256'],
                   sector_size_sha256=proof.get('sector_size_sha256',''))


def run(root,recipe,control,only=None,complete=False):
    plan = {j['id']:j for j in read(root/'plan.json')['queue']}
    jobs = [j for j in select(read(recipe)) if j['profile'] in PRIOR]
    request = [job['id'] for job in jobs]
    check(request and (not only or set(only)<=set(request)) and not (only and complete),'unknown subset')
    manifest = read(V2/'annotations/val_full.json')
    images = [{k:im[k] for k in ('id','width','height')} for im in manifest['images']]
    categories = [c['id'] for c in manifest['categories']]
    check(categories==list(range(1,72)) and len(images)==1228,'dataset layout changed')
    frozen = read(control)
    cache = screen(root,frozen)
    groups = {}
    for job in jobs:
        if only and job['id'] not in only:
            continue
        original = parent_key(job,plan.values())
        if not (root/original/'audit.json').exists():
            check(not only and not complete,'missing cached student '+original)
            continue
        groups.setdefault(original,[]).append(job)
    path = root/'prior_cpu.csv'
    results = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                check(row['job'] not in results and row['job'] in {output_id(k) for k in request},'bad prior table')
                results[row['job']] = row
    check(groups,'no complete inputs')
    for original,subset in groups.items():
        for row in assess(root,images,categories,plan,original,subset,frozen,cache):
            key = row['job']
            if key in results:
                check(row['predictions_sha256']==results[key]['predictions_sha256'],'CPU replay changed')
            results[key] = row
            table(path,[results[output_id(k)] for k in request if output_id(k) in results])
    check(not complete or len(results)==len(request),'incomplete prior table')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'prior_views.json')
    cli.add_argument('--control',type=Path,default=DEFAULT.parent/'sector.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
