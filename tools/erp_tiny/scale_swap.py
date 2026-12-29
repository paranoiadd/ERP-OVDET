"""Diagnostic only: hold views fixed and swap 90k students between the three scales."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

try:
    from .audit import check, read, save
    from .consensus import branches
    from .fusion import coco_rows
    from .quality import vote
    from .quality_replay import sources
except ImportError:
    from audit import check, read, save
    from consensus import branches
    from fusion import coco_rows
    from quality import vote
    from quality_replay import sources


def mix(strategy, inputs, i, w, h):
    if len(strategy)!=3 or not set(strategy)<=set('df'):
        raise ValueError('one source per scale')
    views = ('native', *branches(w,h))
    empty = np.empty((0,6))
    chosen = tuple(inputs[key][v].get(i,empty) for key,v in zip(strategy,views))
    result = vote(chosen,views,w,h).copy()
    result[:,1] = result[:,1].astype(np.float32)
    return coco_rows(i,result),len(views)


def run(base):
    images, a, h1, w1 = sources(base, 'dense')
    manifest, b, h2, w2 = sources(base, 'focus')
    check(w1!=w2 and images==manifest, 'unmatched inputs')
    inputs = {'d':a, 'f':b}
    models = {'d':w1, 'f':w2}
    checks = {'ddd':'f_dense_vote', 'fff':'f_dense_focus_vote'}
    files = ('scale_swap.py','quality_replay.py','quality.py','consensus.py',
             'geometry.py','size_policy.py','fusion.py')
    code = {f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in files}
    strategies = [''.join(s) for s in product('df',repeat=3)]
    for s in list(checks)+[t for t in strategies if t not in checks]:
        folder = base/('swap_'+s)
        job = dict(description='双权重回放 '+s+'，依次指定原生、低倍细节与高倍细节的权重',
                   source='two_students', profile='swap_'+s, policy='support',
                   checkpoints=models, inputs={**h1,**h2}, selector=s, code=code)
        if folder.exists() and s not in checks:
            old = read(folder/'done.json')
            check(old['job']==job and old['predictions_sha256']==sha256((folder/'predictions.bbox.json').read_bytes()).hexdigest(),
                  'existing scale swap differs')
            continue
        out = []
        start = time.perf_counter()
        n = 0
        for im in images:
            rows, count = mix(s, inputs, im['id'], im['width'], im['height'])
            out.extend(rows)
            n += count
        elapsed = time.perf_counter()-start
        check(n==3532, 'different view budget')
        if s in checks:
            key = checks[s]
            meta = read(base/key/'done.json')
            raw = (base/key/'predictions.bbox.json').read_bytes()
            check(meta['input_sha256']==models[s[0]] and meta['predictions_sha256']==sha256(raw).hexdigest(),
                  'inconsistent control')
            check(out==json.loads(raw), 'same-weight replay changed a prediction')
            print(s,'exact live control',len(out),flush=True)
        else:
            blob = json.dumps(out,separators=(',',':'),allow_nan=False).encode()
            result = dict(job=job,two_students=True,full_compute_replay=True,forward_count=n,
                          boxes=len(out),merge_cpu_s=elapsed,predictions_sha256=sha256(blob).hexdigest())
            folder.mkdir()
            save(folder/'predictions.bbox.json',blob)
            save(folder/'done.json',result)
            print(s,n,'forwards',len(out),'boxes',flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    run(cli.parse_args().base)
