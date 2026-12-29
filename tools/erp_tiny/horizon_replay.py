"""Check each strip result from independent native predictions and its saved strip detections."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .prepare import native_key
    from .audit import V2, check, read, table
    from .fusion import load_source, merge, coco_rows
    from .horizon import PROFILES as STRIPS, layout
except ImportError:
    from prepare import native_key
    from audit import V2, check, read, table
    from fusion import load_source, merge, coco_rows
    from horizon import PROFILES as STRIPS, layout


def unpack(rows, shapes, categories):
    if rows.ndim!=2 or rows.shape[1]!=8 or not np.isfinite(rows).all():
        raise ValueError('bad strip archive')
    check(np.all(rows[:,1]==0) and np.isin(rows[:,2],categories).all() and
          np.all(rows[:,:3]==np.floor(rows[:,:3])), 'view, image or category id')
    check(np.all((rows[:,3]>=.01)&(rows[:,3]<=1)) and
          np.all(rows[:,6:]>rows[:,4:6]), 'invalid strip score or box')
    cuts = np.flatnonzero(np.diff(rows[:,0]))+1
    result = {}
    if not len(rows):
        return result
    for batch in np.split(rows,cuts):
        key = int(batch[0,0])
        check(key in shapes and key not in result and len(batch)<=100,'bad strip group')
        roi = shapes[key].roi
        bounds = batch[:,4:]
        check((bounds[:,0]>=0).all() and (bounds[:,2]<=roi.width).all() and
              (bounds[:,1]>=roi.y).all() and (bounds[:,3]<=roi.y+roi.height).all(),
              'not in strip')
        result[key] = batch[:,2:].astype(np.float64)
    return result


def validate(base, parent, folder, images, categories):
    body = read(folder/'done.json')
    job = body['job']
    native = read(base/parent/'done.json')
    check(native['input_sha256']==body['input_sha256'] and native['job']['source']==job['source']
          and native['job']['profile']=='native' and native['job']['action']=='infer',
          'different native checkpoint')
    left, source_digest = load_source(base,parent,images)
    detail_path = folder/'windows.npz'
    check(sha256(detail_path.read_bytes()).hexdigest()==body['windows_sha256'] and
          body['windows']==len(images), 'incomplete detail archive')
    specs = {im['id']:layout(im['width'],im['height'],job['profile']) for im in images}
    check(read(folder/'timing.json')['choices']=={str(k):s.geometry for k,s in specs.items()},
          'different crop size or position')
    with np.load(detail_path,allow_pickle=False) as archive:
        right = unpack(archive['rows'],specs,categories)
    empty = np.empty((0,6))
    rows = []
    for im in images:
        i = im['id']
        merged = merge(left.get(i,empty),right.get(i,empty),im['width'],im['height'],'support')
        merged[:,1:] = merged[:,1:].astype(np.float32)
        rows.extend(coco_rows(i,merged))
    path = folder/'predictions.bbox.json'
    check(body['predictions_sha256']==sha256(path.read_bytes()).hexdigest(),'different validation export')
    check(rows==read(path),folder.name+' differs after independently merging the same observations')
    return dict(job=folder.name,native=parent,profile=job['profile'],frames=len(specs),
                padded_detail_pixels=sum(spec.padded_pixels for spec in specs.values()),
                detail_boxes=sum(map(len,right.values())),merged_boxes=len(rows),
                input_sha256=body['input_sha256'], native_sha256=source_digest,
                detail_sha256=body['windows_sha256'], predictions_sha256=body['predictions_sha256'])


def run(base,complete=False):
    metadata = read(V2/'annotations/val_full.json')
    images = metadata['images']
    categories = [c['id'] for c in metadata['categories']]
    rows,missing = [],[]
    for job in read(base/'plan.json')['queue']:
        if job['profile'] not in STRIPS:
            continue
        folder = base/job['id']
        if not (folder/'audit.json').is_file():
            missing.append(job['id'])
            continue
        check(job==read(folder/'done.json')['job'],'changed settings')
        source = native_key(job['source'])
        item = validate(base,source,folder,images,categories)
        print(item['job'],item['merged_boxes'],'matched')
        rows.append(item)
    check(rows and (not complete or not missing),'missing strip results')
    table(base/'horizon_replay.csv',rows)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
