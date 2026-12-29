"""Paired confidence intervals and per-source hit counts for the texture gate experiment."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

try:
    from .bag_effects import annotation,check,classes,effect,measure,read,resample,scores,table
    from .small_crossings import masks,sources
    from .ring_pair import MODEL
    from . import solid_angle as angular
except ImportError:
    from bag_effects import annotation,check,classes,effect,measure,read,resample,scores,table
    from small_crossings import masks,sources
    from ring_pair import MODEL
    import solid_angle as angular


def run(root):
    gt = annotation('novel')
    tests,counts = resample(gt,2000,'scene')
    stamp = sha256(b''.join(Path(__file__).with_name(k+'.py').read_bytes() for k in
                  ('audit','paired','edge_effects'))+counts.tobytes()+str(gt.dataset).encode()).hexdigest()
    _,meta,_ = classes(gt)
    common = np.array([bool(r['supported'])for r in meta.values() if r['small_gt']])
    ids,groups = masks(gt,sources(gt))
    with (root/'ring_replay.csv').open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    ground = {mode:angular.strict_ground(gt,mode) for mode in angular.MODES}
    strict = set(ground['pixel'].imgs)
    keep = np.array([k in strict for k in sorted(gt.imgs)])
    check(keep.sum()==870,'changed spherical subset')
    angular_counts = np.vstack([counts[:1,keep],counts[len(tests):,keep]])
    code = sha256(b''.join(Path(__file__).with_name(k+'.py').read_bytes()
                           for k in ('audit','solid_angle','paired'))+
                  json.dumps(ground['pixel'].dataset,sort_keys=True).encode()).hexdigest()
    panel = defaultdict(dict)
    outcomes,changes = [],[]
    def count(name,seed,mode):
        with np.load(root/name/'per_gt.npz',allow_pickle=False) as f:
            check(np.array_equal(ids,f['ids']),'wrong order')
            hit = f['matches'][:,:2].astype(bool)
        for key,mask in groups.items():
            outcomes.append(dict(job=name,mode=mode,seed=seed,group=key,gt=int(mask.sum()),
                hit50=int(hit[mask,0].sum()),hit75=int(hit[mask,1].sum())))
    for r in records:
        seed,mode,name = int(r['seed']),r['mode'],r['job']
        done = read(root/name/'done.json')
        ref = read(root/r['reference']/'done.json')
        check(done['external_teacher'] and done['input_sha256']==ref['input_sha256']
              and done['job']['seed']==seed and done['boxes']==ref['boxes'] and r['gate']==MODEL
              and seed not in panel[mode] and done['predictions_sha256']==r['predictions_sha256']==
              sha256((root/name/'predictions.bbox.json').read_bytes()).hexdigest(),'changed detector')
        values,draws = measure(root,name,gt,counts,common)
        for metric,x in scores(root,name,gt,counts,stamp).items():
            if metric=='AP50':
                check(np.allclose(x,draws['Novel_AP50'],rtol=0,atol=1e-7),'different AP50')
            draws['Novel_'+metric] = x
        rows,pin = angular.subset(root,name,strict)
        for tag,ann in ground.items():
            for metric,x in angular.evaluate(root,name,ann,tag,rows,pin,angular_counts,code).items():
                field = 'strict_'+tag+'_'+metric
                values[field] = x[0]
                # Keep full and bootstrap samples in step with the whole-dataset paired draws.
                draws[field] = np.r_[x[0],np.full(len(tests)-1,np.nan),x[1:]]
        panel[mode][seed] = values,draws
        count(name,seed,mode)
        if mode=='linear':
            for stage in ('mix','bands'):
                pre = name.removesuffix('_confident')+'_'+stage
                prior = read(root/pre/'done.json')
                check(prior['input_sha256']==done['input_sha256'] and prior['predictions_sha256']==
                      read(root/pre/'audit.json')['predictions_sha256'],'changed geometry reference')
                count(pre,seed,'before_recovery_'+stage)
    check(len(records)==9 and set(panel)=={'linear','bands','combined'} and
          all(sorted(s)==[3407,3408,3409] for s in panel.values()),'missing gate trials')
    for a,b in [('linear','bands'),('linear','combined'),('bands','combined')]:
        result = effect(panel,{a:-1,b:1},len(tests))
        for metric,(low,high) in result['scene_intervals'].items():
            summary = result['effect'][metric]
            changes.append(dict(reference=a,candidate=b,metric=metric,delta=summary['mean'],low=low,high=high,
                                **{'s'+str(k):v for k,v in zip(result['matched_seeds'],summary['per_seed'])}))
    table(root/'ring_hits.csv',outcomes)
    table(root/'ring_effects.csv',changes)
    print(len(changes),'paired changes',len(outcomes),'hit counts')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
