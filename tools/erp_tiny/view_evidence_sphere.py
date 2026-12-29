"""Strict ERP check with identical 2:1 frames, angular size cutoff and spherical box IoU."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import gzip
import numpy as np

try:
    from . import solid_angle as sphere
    from .audit import check, annotation, read, table
    from .paired import resample
    from .view_reserve_replay import checksum, PARENTS
except ImportError:
    import solid_angle as sphere
    from audit import check, annotation, read, table
    from paired import resample
    from view_reserve_replay import checksum, PARENTS


def run(replay,controls,out,draws,complete):
    out.mkdir(exist_ok=True,parents=True)
    gt = annotation('novel')
    tests,counts = resample(gt,draws,'scene')
    mode = 'angular_sphere'
    target = sphere.strict_ground(gt,mode)
    keep = np.array([i in target.imgs for i in sorted(gt.imgs)])
    check(keep.sum()==870 and len(target.anns)==5778 and
          sum(a['area']<=1024. for a in target.anns.values())==1019,'changed spherical subset')
    weights = np.vstack([counts[:1,keep],counts[len(tests):,keep]])
    stamp = sha256(b''.join(Path(__file__).with_name(n+'.py').read_bytes() for n in
                   ('solid_angle','paired','audit','view_evidence_sphere'))+
                   json.dumps(target.dataset,sort_keys=True).encode()).hexdigest()
    scores,effects = [],[]
    for family in ('context','tight'):
        for arm in PARENTS:
            path = controls if arm=='dual' else replay
            cases = ('identity','evidence','protected','kept') if arm=='dual' else ('identity','slots')
            by_case = {k:[] for k in cases}
            for seed in (3407,3408,3409):
                key = PARENTS[arm].format('rb_'+family+('' if seed==3407 else '_'+str(seed)))
                for case in cases:
                    folder = path/key/case
                    if not (folder/'metrics.json').exists():
                        check(not complete,'incomplete results '+key+' '+case)
                        continue
                    rec = read(folder/'metrics.json')
                    f = folder/'predictions.json.gz'
                    check(rec['parent']==key and rec['case']==case and rec['seed']==seed and
                          rec['sha256']==checksum(f),'unexpected replay')
                    subset = [r for r in json.loads(gzip.decompress(f.read_bytes())) if r['image_id'] in target.imgs]
                    values = sphere.evaluate(out,key+'_'+case,target,mode,subset,rec['sha256'],weights,stamp)
                    by_case[case].append(values)
                    scores.append(dict(family=family,arm=arm,seed=seed,parent=key,case=case,
                                       **{k:v[0]for k,v in values.items()}))
                    print(key,case,round(values['AP50_s'][0],3),flush=True)
            if any(len(x)!=3 for x in by_case.values()):
                continue
            for key in cases[1:]:
                for metric in ('AP50_s','AP_s','AP50'):
                    ref,after = [np.mean([v[metric]for v in by_case[k]],axis=0)for k in ('identity',key)]
                    diff = after-ref
                    lo,hi = np.percentile(diff[1:],[2.5,97.5])
                    effects.append(dict(family=family,arm=arm,case=key,metric=metric,
                                    baseline=ref[0],output=after[0],delta=diff[0],low=lo,high=hi,draws=draws))
    if complete:
        check(len(scores)==48 and len(effects)==30,'incomplete spherical results')
        table(out/'spherical_results.csv',scores)
        table(out/'spherical_contrasts.csv',effects)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    for k in ('replay','controls','out'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--draws',type=int,default=2000)
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
