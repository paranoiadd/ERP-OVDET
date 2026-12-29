"""Apply a frozen sector prior to recorded student boxes. No detector or optimizer needed."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

try:
    from .audit import check, read, save, table
    from .fusion import by_image
    from .nested_replay import score
    from .prepare import native_key
    from .sector_prior import MODES, load_table
    from .sector_size import MODES as SIZE_MODES, load_scale
except ImportError:
    from audit import check, read, save, table
    from fusion import by_image
    from nested_replay import score
    from prepare import native_key
    from sector_prior import MODES, load_table
    from sector_size import MODES as SIZE_MODES, load_scale


def apply(images, rows, native, model):
    ids = {im['id'] for im in images}
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['image_id']].append(i)
    anchors = by_image(native)
    check(len(ids)==len(images) and set(groups)<=ids and set(anchors)<=ids,'image id outside manifest')
    empty = np.empty((0,6))
    result = list(rows)
    for im in images:
        key = im['id']
        if key not in groups:
            continue
        indices = groups[key]
        items = [rows[i] for i in indices]
        det = by_image(items)[key]
        check(len(items)==len(det) and len(items)<=100,'object budget or empty box')
        calibrated = model.adjust(det,anchors.get(key,empty),im['width'],im['height'])
        for i,q in zip(indices,calibrated[:,1]):
            if rows[i]['score']!=q:
                result[i] = dict(rows[i],score=float(q))
    return result


def input_record(root,key,plan):
    meta = read(root/key/'done.json')
    raw = (root/key/'predictions.bbox.json').read_bytes()
    check(meta['job']==plan[key] and meta['job']['action']=='infer'
          and sha256(raw).hexdigest()==meta['predictions_sha256'],'unverified predictions '+key)
    return meta, json.loads(raw)


def export(folder,rows,job,digest,sha):
    if folder.exists():
        old = read(folder/'done.json')
        check(old['job']==job and old['predictions_sha256']==sha and old['input_sha256']==digest and
              sha256((folder/'predictions.bbox.json').read_bytes()).hexdigest()==sha,'changed sector run')
        return
    folder.mkdir(exist_ok=False)
    save(folder/'predictions.bbox.json',rows)
    save(folder/'done.json',dict(job=job,predictions_sha256=sha,input_sha256=digest))


def records(root,key,images,plan,recipe,export_modes,size=False):
    meta,rows = input_record(root,key,plan)
    origin = native_key(meta['job']['source'])
    coarse,native = input_record(root,origin,plan)
    check(meta['input_sha256']==coarse['input_sha256'] and coarse['job']['profile']=='native',
          'the coarse view must come from the same weights')
    source = meta['input_sha256']
    priors = root/('sector_size.json' if size else 'sector_prior.json')
    digest = recipe['size_sha256' if size else 'table_sha256']
    code = {k:sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
            for k in ('sector_prior.py','sector_replay.py')}
    raw = read(priors)
    check(raw['code']['sector_prior.py']==code['sector_prior.py'],'prior implementation changed')
    if size:
        check(raw['code']['sector_size.py']==sha256(Path(__file__).with_name('sector_size.py').read_bytes()).hexdigest()
              and raw['general_sha256']==recipe['table_sha256'],'size prior implementation changed')
    for mode in (SIZE_MODES if size else ('none',*MODES)):
        if mode=='none':
            pred = rows
            elapsed = 0.
        else:
            prior,_ = (load_scale if size else load_table)(priors,mode,digest)
            start = time.perf_counter()
            pred = apply(images,rows,native,prior)
            elapsed = time.perf_counter()-start
        body = json.dumps(pred,allow_nan=False,separators=(',',':')).encode()
        sha = sha256(body).hexdigest()
        if mode in export_modes:
            settings = dict(source=key,native=origin,policy=mode,table_sha256=digest,
                            hashes={key:meta['predictions_sha256'],origin:coarse['predictions_sha256']},code=code)
            export(root/('sp_'+mode+'_'+key),body,settings,source,sha)
        metrics = score(pred)
        audit = read(root/key/'audit.json')
        check(abs(metrics['Base_AP50']-audit['scores']['Base_AP50'])<1.e-7,'changed Base ordering')
        if mode=='none':
            for label in ('AP_s','AP50_s','Novel_AP50','Novel_AP'):
                field = label if label.startswith('Novel_') else 'Novel_'+label
                check(abs(metrics[label]-audit['scores'][field])<1.e-7,'inconsistent reference')
        changed = sum(x['score']!=y['score'] for x,y in zip(rows,pred))
        print(key,mode,*(round(metrics[v],4) for v in ('AP_s','common_AP_s','AP50_s','Novel_AP50','Novel_AP')),
              metrics['tp122'],metrics['tp614'],flush=True)
        yield dict(job=key,mode=mode,**metrics,changed=changed,boxes=len(rows),native=origin,
                   seconds=elapsed,input_sha256=source,source_sha256=meta['predictions_sha256'],
                   native_sha256=coarse['predictions_sha256'],output_sha256=sha,
                   table_sha256=digest,code_sha256=code['sector_replay.py'])


def run(root,recipe,only=None,export_modes=(),complete=False,size=False):
    cfg = read(recipe)
    plan = {x['id']:x for x in read(root/'plan.json')['queue']}
    requested = cfg['size_jobs' if size else 'jobs']
    modes = SIZE_MODES if size else ('none',*MODES)
    digest = cfg['size_sha256' if size else 'table_sha256']
    check(len(requested)==len(set(requested)) and set(requested)<=set(plan),'unexpected sector job')
    check(not only or set(only)<=set(requested),'unplanned input')
    check(not (complete and only) and set(export_modes)<=set(modes),'incompatible mode')
    # Only image sizes are given to the score adjustment, never val annotations.
    images = [{k:im[k] for k in ('id','width','height')} for im in read(
        Path(__file__).resolve().parents[2]/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']]
    path = root/('sector_size_results.csv' if size else 'sector_results.csv')
    finished = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                check(row['job'] in requested and row['table_sha256']==digest and row['mode'] in modes,'changed sector recipe')
                finished[row['job'],row['mode']] = row
    for key in only or requested:
        if not (root/key/'audit.json').is_file():
            check(not only and not complete,'missing result '+key)
            continue
        for item in records(root,key,images,plan,cfg,export_modes,size):
            pair = key,item['mode']
            if pair in finished:
                check(finished[pair]['output_sha256']==item['output_sha256'],'prior changed '+key)
            finished[pair] = item
        table(path,list(finished.values()))
    check(finished and (not complete or len(finished)==len(requested)*len(modes)),
          'incomplete sector screen')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=Path('configs/baron/ov_erp/tiny/sector.json'))
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--export-modes',nargs='+',choices=(*MODES,*SIZE_MODES),default=())
    cli.add_argument('--size',action='store_true',help='replay a separate scale-conditioned panel')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
