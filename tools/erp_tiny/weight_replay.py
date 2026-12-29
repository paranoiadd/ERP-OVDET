"""Factorial assignment of two checkpoints to the same ERP image views, on CPU."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .admission_replay import (V2, by_image, check, detector_rows, digest, exported, input_record,
                                   load_models, load_table, measurements, read, specs, split_views, table, windows)
    from .local_result import archive
    from .prepare import DEFAULT, native_key
    from .student_prior import PROFILES, SELECTION, load_prior
    from .view_weights import KEYS, PROFILE, contrasts, detect, route
except ImportError:
    from admission_replay import (V2, by_image, check, detector_rows, digest, exported, input_record,
                                  load_models, load_table, measurements, read, specs, split_views, table, windows)
    from local_result import archive
    from prepare import DEFAULT, native_key
    from student_prior import PROFILES, SELECTION, load_prior
    from view_weights import KEYS, PROFILE, contrasts, detect, route


METRICS = ('AP_s','common_AP_s','AP50_s','Novel_AP50','Novel_AP','Base_AP50',
           'small_hits','u8_hits','tp122','tp614')


def bank(root, plan, key, shapes, categories, box_sha, quality_sha):
    meta, _ = input_record(root, key, plan)
    job = plan[key]
    source = native_key(job['source'])
    coarse, rows = input_record(root, source, plan)
    check(job['profile'] == SELECTION[PROFILE].parent and plan[source]['profile'] == 'native'
          and all(job[k] == plan[source][k] for k in ('seed','config','source'))
          and meta['input_sha256'] == coarse['input_sha256']
          and meta['box_sha256'] == box_sha and meta['calibration_sha256'] == quality_sha
          and meta['predictions_sha256'] == read(root/key/'audit.json')['predictions_sha256']
          and coarse['predictions_sha256'] == read(root/source/'audit.json')['predictions_sha256'],
          'checkpoint, geometry or calibration mismatch at '+key)
    geometry = {str(i):[s.geometry for s in v] for i,v in shapes.items()}
    packed = windows(root/key, meta, geometry)
    detailed = split_views(packed, shapes, categories)
    check(len(detailed) == 2, 'expected a two- or three-scale dataset')
    proof = dict(job=key, native=source, native_sha256=coarse['predictions_sha256'],
                 **{k:meta[k] for k in ('input_sha256','predictions_sha256','windows_sha256')})
    return (by_image(rows), *detailed), proof


def predictions(images, banks, key, model, quality, prior):
    out, large = [], []
    blank = np.empty((0,6))
    for im in images:
        i, w, h = im['id'], im['width'], im['height']
        omit = len(route(key,w,h)) == 2
        raw = [[part.get(i,blank) for j,part in enumerate(bank) if not (omit and j == 1)]
               for bank in banks]
        result = detect(key, *raw, w, h, model, quality, prior, zero_based=False)
        check(len(result)<=100, 'output budget exceeded')
        rows = exported(i,result)
        if omit:
            large.extend(rows)
        out.extend(rows)
    return detector_rows(out), digest(large)


def factorial(cache, pairs):
    out = []
    for tag in pairs:
        if not all((tag,key) in cache for key in KEYS):
            continue
        for metric in METRICS:
            values = {key:float(cache[tag,key][metric]) for key in KEYS}
            for slot, changes in contrasts(values).items():
                out.append(dict(pair=tag, view=slot, metric=metric,
                                total=values['bbb']-values['aaa'], **changes))
    return out


def verify_endpoints(root, records):
    controls = {}
    for name in ('main','transfer','seeds'):
        path = root/('admission_'+name+'.csv')
        if path.exists():
            with path.open(encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    if r['method']=='protected':
                        controls[r['job']] = r['output_sha256']
    shared, two = {}, {}
    for r in records:
        sel = r['choice']
        if sel in ('aaa','bbb'):
            k = r[sel[0]]
            expected = shared.setdefault(k, controls.get(k,r['predictions_sha256']))
            check(expected == r['predictions_sha256'],'inconsistent single-checkpoint control '+k)
        token = (r['pair'],sel[0],sel[2])
        check(two.setdefault(token,r['large_sha256'])==r['large_sha256'],
              'middle assignment leaked into a two-view image')


def run(root, recipe, only=None, complete=False, recheck=False, export=()):
    cfg = read(recipe)
    pairs = cfg['pairs']
    plan = {x['id']:x for x in read(root/'plan.json')['queue']}
    check(all(len(set(j))==len(j)==2 and set(j)<=set(plan) for j in pairs.values())
          and (not only or set(only)<=set(pairs)) and not (only and complete)
          and set(export)<=set(KEYS),'invalid weight assignment comparison')
    manifest = read(V2/'annotations/val_full.json')
    images = manifest['images']
    categories = [x['id'] for x in manifest['categories']]
    shapes = specs(images,PROFILES[PROFILE])
    calls = sum(1+len(v) for v in shapes.values())
    check(len(shapes)==len(images)==1228 and calls==3402 and categories==list(range(1,72)),
          'changed view count or class list')
    box, box_sha = load_models(root/'box_models.json')
    quality, quality_sha = load_table(root/'quality.json')
    sector, proof = load_prior(PROFILE,root,dict(sector_sha256=cfg['sector']))
    code = digest({n:sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                   for n in ('weight_replay','view_weights','student_prior','admission','admission_replay',
                             'sector_prior','nested','quality','fusion','box_policy','consensus')})
    proof.update(box_sha256=box_sha,quality_sha256=quality_sha,code_sha256=code)
    path = root/'view_weights.csv'
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                k = r['pair'],r['choice']
                check(k[0] in pairs and k[1] in KEYS and k not in cache and pairs[k[0]]==[r['a'],r['b']]
                      and r['code_sha256']==code,'unverified result')
                cache[k] = r
    for tag in only or pairs:
        a,b = pairs[tag]
        if not all((root/k/'audit.json').exists() for k in (a,b)):
            check(not (only or complete),'missing inputs '+tag)
            continue
        first, pa = bank(root,plan,a,shapes,categories,box_sha,quality_sha)
        second, pb = bank(root,plan,b,shapes,categories,box_sha,quality_sha)
        check(pa['input_sha256']!=pb['input_sha256'],'two distinct checkpoints required')
        details = dict(proof,a=pa,b=pb)
        signature = digest(details)
        for key in KEYS:
            old = cache.get((tag,key))
            if old:
                check(old['inputs_sha256']==signature,'changed checkpointer or view archive')
                if not recheck and key not in export:
                    continue
            rows, large = predictions(images,(first,second),key,box['flat'],quality['repeat'],sector)
            h = digest(rows)
            if old:
                check(h==old['predictions_sha256'] and large==old['large_sha256'],'changed prediction')
            rec = dict(pair=tag,a=a,b=b,choice=key,models=len(set(key)),forwards=calls,boxes=len(rows),
                       **measurements(rows,root/a),inputs_sha256=signature,predictions_sha256=h,
                       large_sha256=large,code_sha256=code)
            cache[tag,key] = rec
            verify_endpoints(root,cache.values())
            if key in export:
                anchor = b if key=='bbb' else a
                archive(root,'mx_'+tag+'_'+key,anchor,key,'按视图选用学生权重 '+tag+' '+key,
                        rows,details,extra_model=b if len(set(key))>1 else '')
            print(tag,key,*(round(rec[t],4) for t in METRICS),flush=True)
            table(path,[cache[t,j] for t in pairs for j in KEYS if (t,j) in cache])
        effects = factorial(cache,pairs)
        if effects:
            table(root/'view_weight_effects.csv',effects)
    verify_endpoints(root,cache.values())
    check(cache and (not complete or len(cache)==8*len(pairs)),'missing assignments')
    print(len(cache),'assignments',len(factorial(cache,pairs)),'marginal effects')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'view_weights.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    cli.add_argument('--export',nargs='+',choices=KEYS,default=())
    run(**vars(cli.parse_args()))
