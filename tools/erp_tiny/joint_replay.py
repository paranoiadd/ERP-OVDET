"""Compare fixed native + 3x views and three-view joint calibration before live validation."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

try:
    from .audit import check, read, save
    from .box_policy import adjust
    from .box_vote import load_models
    from .consensus import branches
    from .fusion import coco_rows, merge
    from .quality import vote, load_table
    from .quality_replay import INPUTS, sources
except ImportError:
    from audit import check, read, save
    from box_policy import adjust
    from box_vote import load_models
    from consensus import branches
    from fusion import coco_rows, merge
    from quality import vote, load_table
    from quality_replay import INPUTS, sources

CONTROLS = {'orig':('e_vote','a_s30'), 'focus':('f_dense_focus_vote','pair_g30'),
            'dense':('f_dense_vote','pair_h30')}


def exported(i,det):
    # Device export is float32 in xyxy, before COCO converts to xywh.
    rows = det.copy()
    rows[:,1:] = rows[:,1:].astype(np.float32)
    return coco_rows(i,rows)


def run(base,bundle):
    models, boxes_sha = load_models(base/'box_models.json')
    quality, quality_sha = load_table(base/'quality.json')
    images, data, hashes, checkpoint = sources(base,bundle)
    triple, pair = CONTROLS[bundle]
    inputs = INPUTS[bundle]
    files = ('box_policy.py','joint_replay.py','box_vote.py','quality_replay.py','quality.py',
             'fusion.py','stability.py','geometry.py','size_policy.py','consensus.py')
    code = {f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in files}
    options = ('fixed_pixel','fixed_flat','fixed_sphere','joint')
    results = {m:[] for m in options}
    checks = {key:[] for key in (triple,pair)}
    empty = np.empty((0,6))
    passes = dict(adjacent=0,fixed=0)
    start = time.perf_counter()
    for im in images:
        i,w,h = im['id'],im['width'],im['height']
        views = ('native',*branches(w,h))
        raw = tuple(data[k].get(i,empty) for k in views)
        chosen = vote(raw,views,w,h)
        checks[triple].extend(exported(i,chosen))
        if len(views)>1:
            chosen = adjust(chosen,raw,views,w,h,models['flat'],quality['repeat'])
        results['joint'].extend(exported(i,chosen))
        passes['adjacent'] += len(views)
        two = (raw[0],data['triple'].get(i,empty))
        det = merge(*two,w,h,'support')
        checks[pair].extend(coco_rows(i,det))
        passes['fixed'] += 2
        for mode in ('pixel','flat','sphere'):
            out = adjust(det,two,('native','triple'),w,h,models[mode])
            check(np.array_equal(det[:,:2],out[:,:2]), 'changed score or label')
            results['fixed_'+mode].extend(exported(i,out))
    elapsed = time.perf_counter()-start
    for k,rows in checks.items():
        meta = read(base/k/'done.json')
        raw = (base/k/'predictions.bbox.json').read_bytes()
        check(sha256(raw).hexdigest()==meta['predictions_sha256'] and json.loads(raw)==rows,
              'failed to recover control '+k)
    check(passes==dict(adjacent=3532,fixed=2456),'changed forward count')
    print(bundle,'exact controls',triple,pair,passes,flush=True)
    for key,rows in results.items():
        joint = key=='joint'
        name = 'bx_'+bundle+'_'+key
        used = inputs if joint else (inputs[0],inputs[-1])
        job = dict(coarse=used[0],detail='+'.join(used[1:]),policy='support',selector=key,
                   hashes={k:hashes[k] for k in used},code=code,
                   box_sha256=None if key=='fixed_pixel' else boxes_sha,
                   calibration_sha256=quality_sha if joint else None)
        path = base/name
        blob = json.dumps(rows,separators=(',',':'),allow_nan=False).encode()
        if path.exists():
            old = read(path/'done.json')
            check(old['job']==job and old['predictions_sha256']==sha256(blob).hexdigest()
                  and (path/'predictions.bbox.json').read_bytes()==blob,'changed result')
            continue
        meta = dict(job=job,control=triple if joint else pair,full_compute_replay=True,
                    input_sha256=checkpoint,predictions_sha256=sha256(blob).hexdigest(),
                    forward_count=passes['adjacent' if joint else 'fixed'],
                    shared_replay_cpu_s=elapsed,boxes=len(rows))
        path.mkdir()
        save(path/'predictions.bbox.json',blob)
        save(path/'done.json',meta)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('--bundle',choices=list(INPUTS),default='orig')
    run(**vars(cli.parse_args()))
