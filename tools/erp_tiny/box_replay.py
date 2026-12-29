"""Fixed detections, ordering and 3,532 forwards. Change coordinates only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

try:
    from .audit import check, read, save
    from .box_vote import COLUMNS, apply, support, load_models
    from .consensus import branches
    from .fusion import coco_rows
    from .quality import vote
    from .quality_replay import INPUTS, sources
except ImportError:
    from audit import check, read, save
    from box_vote import COLUMNS, apply, support, load_models
    from consensus import branches
    from fusion import coco_rows
    from quality import vote
    from quality_replay import INPUTS, sources


def run(base, bundle='orig', checking=False):
    models, digest = ({'pixel':None}, None) if checking else load_models(base/'box_models.json')
    images, data, hashes, checkpoint = sources(base, bundle)
    names = dict(orig='e_vote', focus='f_dense_focus_vote', dense='f_dense_vote')
    key = names[bundle]
    meta = read(base/key/'done.json')
    src = (base/key/'predictions.bbox.json').read_bytes()
    check(meta['input_sha256']==checkpoint and meta['predictions_sha256']==sha256(src).hexdigest(),
          'wrong control')
    code = {f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in
            ('box_replay.py','box_vote.py','quality_replay.py','quality.py','stability.py',
             'size_policy.py','geometry.py','fusion.py','consensus.py')}
    forwards = 0
    control = []
    empty = np.empty((0,6))
    rows = {k:[] for k in models}
    moved = dict.fromkeys(models, 0)
    start = time.perf_counter()
    for im in images:
        i, w, h = im['id'], im['width'], im['height']
        views = ('native', *branches(w,h))
        raw = tuple(data[v].get(i,empty) for v in views)
        det = vote(raw, views, w, h).copy()
        det[:,1] = det[:,1].astype(np.float32)
        control.extend(coco_rows(i,det))
        forwards += len(views)
        if len(views) > 1:
            terms = support(det, raw, views, w, h)
            if checking:
                np.testing.assert_array_equal(apply(det, terms, np.zeros((2,len(COLUMNS))), w, h), det)
        for mode, model in models.items():
            revised = apply(det,terms,model,w,h) if len(views)>1 else det
            check(np.array_equal(revised[:,:2],det[:,:2]),'changed label, order or score')
            moved[mode] += int(np.count_nonzero((revised[:,2:] != det[:,2:]).any(1)))
            rows[mode].extend(coco_rows(i,revised))
    elapsed = time.perf_counter()-start
    check(forwards==3532 and control==json.loads(src), 'vote does not match end-to-end output')
    print(key,forwards,'forwards,',len(control),'predictions, exact reference, moved',moved,flush=True)
    if checking:
        return
    for mode, result in rows.items():
        coarse,*detail = INPUTS[bundle]
        name = 'box_'+bundle+'_'+mode
        job = dict(coarse=coarse,detail='+'.join(detail),policy='support',hashes=hashes,code=code,
                   selector='box_'+mode,calibration_sha256=digest if mode!='pixel' else None)
        folder = base/name
        blob = json.dumps(result,separators=(',', ':'),allow_nan=False).encode()
        if folder.exists():
            old = read(folder/'done.json')
            check(old['job']==job and old['predictions_sha256']==sha256(blob).hexdigest()
                  and (folder/'predictions.bbox.json').read_bytes()==blob,'changed box vote')
            continue
        info = dict(job=job,control=key,forward_count=forwards,boxes=len(result),
                    predictions_sha256=sha256(blob).hexdigest(),input_sha256=checkpoint,
                    full_compute_replay=True,shared_replay_cpu_s=elapsed,moved=moved[mode])
        folder.mkdir()
        save(folder/'predictions.bbox.json',blob)
        save(folder/'done.json',info)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('--bundle',choices=list(INPUTS),default='orig')
    cli.add_argument('--checking',action='store_true')
    run(**vars(cli.parse_args()))
