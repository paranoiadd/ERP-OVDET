"""Frozen edge regression controls applied after geometric calibration, without changes to scores."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .audit import check, read, table
    from .contour import load, modify, predict
    from .contour_cache import JOBS, cache, predictions
    from .edge_controls import compare, measure
    from .edge_router import load as routing
    from .local_result import archive
except ImportError:
    from audit import check, read, table
    from contour import load, modify, predict
    from contour_cache import JOBS, cache, predictions
    from edge_controls import compare, measure
    from edge_router import load as routing
    from local_result import archive


MODEL = 'c7d2832e63db91aba27ae4120a80ffc3d27297d97125cbb8c192fbae4cff6b53'
CASES = ('none','context','half','full','reverse','small','permutation')


def correction(q,steps,case):
    if case=='none':
        return np.zeros_like(q)
    if case=='context':
        return steps['context']
    if case=='permutation':
        return steps['contour'][np.random.default_rng(3407).permutation(len(q))]
    if case=='small':
        return np.where((np.prod(q[:,2:]-q[:,:2],axis=1)<=1024)[:,None],steps['contour'],0.)
    return steps['contour']*dict(half=.5,full=1.,reverse=-1.)[case]


def update(rows,ids,q,s,delta):
    changed = modify(q,delta,*s.T)
    out = list(rows)
    for idx,new,old in zip(ids,changed,q):
        if np.array_equal(old,new):
            continue
        x,y,u,v = map(float,new)
        out[idx] = dict(rows[idx],bbox=[x,y,u-x,v-y])
    return out


def run(root,only=None,complete=False):
    check(not(only and complete),'partial run marked as complete')
    model = load(root/'contour_model.json',MODEL)
    novel = set(routing(root/'edge_scene.json')['novel'])
    code = sha256(Path(__file__).read_bytes()).hexdigest()
    summary = root/'contour_results.csv'
    done = {}
    if summary.exists():
        with summary.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                k = r['job'],r['method']
                check(k not in done and k[0] in JOBS and k[1] in CASES and r['code_sha256']==code
                      and r['model_sha256']==MODEL,'different experiment')
                done[k] = r
    for job in only or JOBS:
        parent = read(root/job/'done.json')
        rows = predictions(root,job)
        ids,q,s,frame,x,doc = cache(root,job,rows)
        step = {name:predict(x,net) for name,net in model['models'].items()}
        for case in CASES:
            key = job,case
            exp = 'ct_'+job+'_'+case
            if key in done:
                r = done[key]
                check(doc['cache']==r['cache_sha256'] and doc['predictions']==r['source_sha256'],
                      'inputs changed')
                if case!='none':
                    check(read(root/exp/'done.json')['predictions_sha256']==r['predictions_sha256']
                          ==sha256((root/exp/'predictions.bbox.json').read_bytes()).hexdigest(),'lost result')
                continue
            delta = correction(q,step,case)
            out = update(rows,ids,q,s,delta)
            check(case!='none' or rows==out,'identity changed input')
            motion = compare(rows,out,novel)
            values = measure(out,rows)
            digest = doc['predictions']
            if case!='none':
                info = archive(root,exp,job,case,'四边梯度校正 '+case,out,
                               dict(model=MODEL,code=code,cache=doc['cache']),
                               extra_model=parent['extra_model'],external=parent['external_teacher'])
                check(abs(info['scores']['Novel_AP']-values['Novel_AP'])<1.e-6,'evaluation differs')
                digest = info['predictions_sha256']
            done[key] = dict(job=job,method=case,**values,**motion,source_sha256=doc['predictions'],
                             cache_sha256=doc['cache'],code_sha256=code,model_sha256=MODEL,
                             predictions_sha256=digest)
            table(summary,[done[j,c] for j in JOBS for c in CASES if (j,c) in done])
            print(job,case,*(round(values[k],4) for k in ('AP_s','AP50_s','Novel_AP','small_hits75')),flush=True)
    check(not complete or len(done)==len(JOBS)*len(CASES),'incomplete study')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--only',choices=JOBS,nargs='+')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
