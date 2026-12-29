"""Offline ablations from observed native and strip boxes. No mixing of checkpoint lineages."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np

try:
    from .audit import V2, check, read, table
    from .horizon import high_resolution, layout
    from .joint_replay import exported
    from .nested import full
    from .nested_replay import digest, read_scale, read_views, score
    from .strip_pair import PROFILES, fuse_strips
except ImportError:
    from audit import V2, check, read, table
    from horizon import high_resolution, layout
    from joint_replay import exported
    from nested import full
    from nested_replay import digest, read_scale, read_views, score
    from strip_pair import PROFILES, fuse_strips

SOURCES = dict(focus='f_dense_focus_check',base='n90',dense='f_dense_check',
               crop='f_focus_check',frames='r_frames_check')
SCALES = ('thin30','band30','band45')


def cache(base,bundle,images,categories):
    key = SOURCES[bundle]
    source = read(base/key/'done.json')
    checkpoint = source['input_sha256']
    coarse,sha = read_scale(base,key,'native',images,checkpoint)
    arrays,hashes = dict(native=coarse),dict(native=sha)
    for view in SCALES:
        folder = base/('z_'+bundle+'_'+view)
        meta = read(folder/'done.json')
        j = meta['job']
        check(j['id']==folder.name and j['source']==source['job']['source'] and
              meta['input_sha256']==checkpoint and j['action']=='infer' and j['profile']=='combo_'+view,
              'different input checkpoint or strip job')
        shapes = {im['id']:(layout(im['width'],im['height'],j['profile']),) for im in images}
        check(read(folder/'timing.json')['choices']=={str(k):v[0].geometry for k,v in shapes.items()},
              'strip geometry differs from input')
        arrays[view], = read_views(folder,meta,shapes,categories)
        hashes[view] = meta['windows_sha256']
    return arrays,hashes,checkpoint


def combine(policy,arrays,images):
    empty = np.empty((0,6))
    rows = []
    pixels,reference = 0,0
    for image in images:
        i,w,h = image['id'],image['width'],image['height']
        broad = 'band45' if high_resolution(w,h) and policy.broad=='combo_source_band' else 'band30'
        data = [arrays[s].get(i,empty) for s in ('native','thin30',broad)]
        combined = fuse_strips(policy,data,w,h)
        rows.extend(exported(i,combined))
        pixels += sum(v.padded_pixels for v in policy.specs(w,h))
        reference += full(w,h,'triple').padded_pixels
    return rows,pixels,pixels/reference


def run(base,bundle):
    manifest = read(V2/'annotations/val_full.json')
    images = manifest['images']
    ids = [c['id'] for c in manifest['categories']]
    arrays,hashes,checkpoint = cache(base,bundle,images,ids)
    code = ('strip_pair','strip_pair_screen','horizon','nested','nested_replay','geometry',
            'consensus','fusion','joint_replay','operating','audit','support','horizon_replay')
    version = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest() for k in code})
    out = []
    for name,policy in PROFILES.items():
        rows,pixels,relative = combine(policy,arrays,images)
        report = dict(bundle=bundle,profile=name,**score(rows),detail_pixels=pixels,
                      detail_vs_3x=relative,forwards=len(images)*3,boxes=len(rows),
                      rows_sha256=digest(rows),input_sha256=checkpoint,code_sha256=version,
                      **{k+'_sha256':v for k,v in hashes.items()})
        out.append(report)
        print(name,*(round(report[k],3) for k in ('AP_s','AP50_s','common_AP_s','Novel_AP50','Base_AP50')),
              report['tp122'],report['tp614'],flush=True)
    path = base/('strip_pair_'+bundle+'.csv')
    if path.is_file():
        with path.open(encoding='utf-8-sig') as handle:
            previous = list(csv.DictReader(handle))
        check(len(previous)==len(out) and all(p['profile']==r['profile'] and
              p['rows_sha256']==r['rows_sha256'] and p['input_sha256']==r['input_sha256']
              for p,r in zip(previous,out)), 'frozen strip-pair screen differs')
    table(path,out)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('bundle',choices=tuple(SOURCES))
    run(**vars(cli.parse_args()))
