"""Paired within-source scene intervals for fixed-budget view rescue."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import gzip
import json

import numpy as np

try:
    from .audit import annotation, check, read, table
    from .paired import calculate, resample, METRICS
    from .view_reserve import CASES
    from .view_reserve_replay import PARENTS, checksum
except ImportError:
    from audit import annotation, check, read, table
    from paired import calculate, resample, METRICS
    from view_reserve import CASES
    from view_reserve_replay import PARENTS, checksum


def samples(home,key,gt,counts,stamp):
    path = home/key
    expected = read(path/'metrics.json')
    raw = path/'predictions.json.gz'
    seal = checksum(raw)
    check(expected['sha256']==seal and expected['parent']==home.name and expected['case']==key,'wrong prediction file')
    token = stamp+seal
    cache = path/'resample.npz'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as old:
            if old['token'].item()==token:
                return {k:old[k] for k in METRICS}
    vals = calculate(gt,json.loads(gzip.decompress(raw.read_bytes())),counts)
    for k in METRICS:
        check(abs(vals[k][:,0].mean()-expected['Novel_'+k])<1.e-7,'point estimate disagrees')
    np.savez_compressed(cache,token=token,**vals)
    return vals


def contrast(left,right,n_tests):
    """Average the per-seed paired macro differences on each *shared* scene draw."""
    check(len(left)==len(right)>0,'unpaired seeds')
    diffs = []
    for a,b in zip(left,right):
        check(a.shape==b.shape and np.array_equal(np.isnan(a),np.isnan(b)),'different class masks')
        diffs.append(np.nanmean(b-a,axis=0))
    series = np.mean(diffs,axis=0)
    lo,hi = np.percentile(series[n_tests:],[2.5,97.5])
    return series[:n_tests],float(lo),float(hi)


def run(root,arms,families,draws,complete):
    gt = annotation('novel')
    tests,counts = resample(gt,draws,'scene')
    stamp = sha256(counts.tobytes()+str(gt.dataset).encode()+b''.join(
            Path(__file__).with_name(k+'.py').read_bytes() for k in ('paired','audit','view_reserve_effects'))).hexdigest()
    reports = []
    raw = []
    means = []
    for family in families:
        for arm in arms:
            target = 'evidence' if arm=='dual' else 'slots'
            samples_by_seed = []
            records = []
            for seed in (3407,3408,3409):
                src = 'rb_'+family+('' if seed==3407 else '_'+str(seed))
                home = root/PARENTS[arm].format(src)
                if not all((home/k/'metrics.json').is_file() for k in CASES):
                    check(not complete,'missing comparison '+home.name)
                    continue
                proof = read(home/'proof.json')
                check(proof['arm']==arm and proof['seed']==seed and proof['parent']==home.name,
                      'different anchor or seed')
                group = {}
                for k in CASES:
                    rec = read(home/k/'metrics.json')
                    check(rec['case']==k and rec['seed']==seed and rec['parent']==home.name and
                          rec['sha256']==checksum(home/k/'predictions.json.gz'),'stale results')
                    group[k] = rec
                    raw.append(dict(family=family,arm=arm,**rec))
                check(len({(r['Base_AP50'],r['boxes'])for r in group.values()})==1,'base detections changed')
                records.append(group)
                samples_by_seed.append([samples(home,k,gt,counts,stamp)for k in ('identity',target)])
                print(home.name,target,'checked',flush=True)
            if len(samples_by_seed)!=3:
                continue
            for k in CASES:
                fields = ('Novel_AP50_s','Novel_AP_s','Novel_AP','Novel_AP50','Novel_AP75','Base_AP50',
                          'small_hits','u8_hits','tp122','tp614','swaps','gained','lost')
                means.append(dict(family=family,arm=arm,case=k,
                                  **{f:float(np.mean([g[k][f]for g in records]))for f in fields}))
            for metric in METRICS:
                a,b = ([vals[j][metric] for vals in samples_by_seed]for j in (0,1))
                points,lo,hi = contrast(a,b,len(tests))
                reports.append(dict(family=family,arm=arm,case=target,metric=metric,draws=draws,
                                    delta=points[0],low=lo,high=hi,**dict(zip(tests[1:],points[1:]))))
    if complete:
        check(len(reports)==len(METRICS)*len(families)*len(arms),'not all results are paired')
        for name,data in [('reserve_results',raw),('reserve_means',means),('reserve_contrasts',reports)]:
            table(root/(name+'.csv'),data)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--arms',nargs='+',choices=PARENTS,default=list(PARENTS))
    cli.add_argument('--families',nargs='+',choices=['context','tight'],default=['context','tight'])
    cli.add_argument('--draws',type=int,default=2000)
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
