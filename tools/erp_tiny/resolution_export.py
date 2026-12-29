"""Export the complementary Novel input for the portable kit, before geometry and matching."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .scale_complement_replay import (DEFAULT, EMPTY, StudentGeometry, adjust, by_image, check,
        complementary, digest, extra_views, inputs, load_sector, native_key, predictions, read, row)
except ImportError:
    from scale_complement_replay import (DEFAULT, EMPTY, StudentGeometry, adjust, by_image, check,
        complementary, digest, extra_views, inputs, load_sector, native_key, predictions, read, row)


def export(root,spec,prior,geo):
    meta = {k:read(root/v/'done.json') for k,v in spec.items()}
    # Reuse the original integrity checks, including common seed, view layouts and checkpoint.
    _,expected,proof = inputs(root,spec,prior,geo)
    native = native_key(meta['budget']['job']['source'])
    original = by_image(predictions(root,native))
    levels = extra_views(root,geo.images,meta['medium'],meta['zoom'],list(range(1,72)))
    fresh = []
    for im in geo.images:
        i,w,h = im['id'],im['width'],im['height']
        det,_ = complementary(levels,i,w,h)
        det = det[np.isin(det[:,0],prior.novel)]
        if len(det):
            adjusted = adjust(prior,det,original.get(i,EMPTY),w,h,zero_based=False)
            fresh.extend(row(i,x) for x in adjusted)
    revised = dict(geo.refine(fresh,('bands',)))['bands']
    check(digest(revised)==proof['fresh'] and set(by_image(revised))==set(expected),
          'export disagrees with the recorded scale experiment')
    return fresh,proof


def run(root,recipe,only):
    cfg = read(recipe)
    geo = StudentGeometry(root)
    prior,_ = load_sector(root/'sector_prior.json','sector',cfg['sector'])
    for key in only:
        rows,proof = export(root,cfg['jobs'][key],prior,geo)
        path = root/('extra_'+key+'.json')
        payload = json.dumps(rows,separators=(',',':'),allow_nan=False).encode()
        if not path.exists():
            with path.open('xb') as f:
                f.write(payload)
        check(path.read_bytes()==payload,'different input already exists')
        print(key,len(rows),max(map(len,by_image(rows).values())),sha256(payload).hexdigest(),proof['checkpoint'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'scale_complement.json')
    cli.add_argument('--only',nargs='+',default=['rb_tight','student','rb_context'])
    run(**vars(cli.parse_args()))
