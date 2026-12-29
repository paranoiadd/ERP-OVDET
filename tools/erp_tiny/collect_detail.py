"""Collect only unused magnifications from a freshly run student plan. No validation annotations are read."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .scale_complement_replay import (DEFAULT, EMPTY, adjust, by_image, check, complementary,
                                        extra_views, load_sector, native_key, read, row)
except ImportError:
    from scale_complement_replay import (DEFAULT, EMPTY, adjust, by_image, check, complementary,
                                       extra_views, load_sector, native_key, read, row)


def records(root,name,profile):
    if not name or not name.replace('_','').isalnum():
        raise ValueError('invalid job identifier')
    meta = read(root/name/'done.json')
    job = meta['job']
    check(job['action']=='infer' and job['id']==name and job['profile']==profile,'unexpected view profile')
    raw = (root/name/'predictions.bbox.json').read_bytes()
    check(sha256(raw).hexdigest()==meta['predictions_sha256'],'detector output changed')
    return meta,json.loads(raw)


def collect(root,images,prior,spec):
    metadata = read(images)
    if isinstance(metadata,dict):
        metadata = metadata['images']
    index = {r['id'] for r in metadata}
    check(len(index)==len(metadata)>0,'repeated or missing image')
    budget,_ = records(root,spec['budget'],'combo_nested_budget_band_joint')
    medium,_ = records(root,spec['medium'],'combo_nested_band_joint')
    zoom,_ = records(root,spec['zoom'],'combo_band45')
    source = budget['job']['source']
    native,base = records(root,native_key(source),'native')
    check(all(m['input_sha256']==budget['input_sha256'] and
              all(m['job'][k]==budget['job'][k] for k in ('seed','source','config'))
              for m in (medium,zoom,native)),'different student weights')
    groups = by_image(base)
    check(set(groups)<=index,'unrecognized native input')
    levels = extra_views(root,metadata,medium,zoom,list(range(1,72)))
    check(all(set(part)<=index for part in levels),'unrecognized view')
    output,total = [],0
    for im in metadata:
        i,w,h = im['id'],im['width'],im['height']
        det,n = complementary(levels,i,w,h)
        total += n
        novel = det[np.isin(det[:,0],prior.novel)]
        if len(novel):
            boxes = adjust(prior,novel,groups.get(i,EMPTY),w,h,zero_based=False)
            output.extend(row(i,x) for x in boxes)
    return output,dict(source=source,checkpoint=budget['input_sha256'],frames=len(metadata),
                       extra_views=total,detections=len(output))


def run(root,recipe,images,job,output,sector_table=None):
    cfg = read(recipe)
    check(job in cfg['jobs'],'unknown student recipe')
    prior,_ = load_sector(sector_table or root/'sector_prior.json','sector',cfg['sector'])
    rows,meta = collect(root,images,prior,cfg['jobs'][job])
    data = json.dumps(rows,separators=(',',':'),allow_nan=False).encode()
    with output.open('xb') as f:
        f.write(data)
    print(json.dumps(dict(meta,sha256=sha256(data).hexdigest())))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'scale_complement.json')
    cli.add_argument('--images',type=Path,required=True)
    cli.add_argument('--job',required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--sector-table',type=Path)
    run(**vars(cli.parse_args()))
