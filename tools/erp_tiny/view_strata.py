"""Per-category and well-supported-class sensitivity of the three-seed contrasts."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .audit import annotation, check, read, table
    from .paired import resample
    from .support import classes
    from .view_reserve_effects import contrast, samples
    from .view_reserve_replay import PARENTS
except ImportError:
    from audit import annotation, check, read, table
    from paired import resample
    from support import classes
    from view_reserve_effects import contrast, samples
    from view_reserve_replay import PARENTS


def run(reserve,kept,out,draws):
    out.mkdir(exist_ok=True,parents=True)
    gt = annotation('novel')
    _,metadata,_ = classes(gt)
    names = [name for name,info in metadata.items()if info['small_gt']]
    supported = np.asarray([bool(metadata[k]['supported'])for k in names])
    check(len(names)==15 and supported.sum()==10,'changed small class support')
    tests,counts = resample(gt,draws,'scene')
    stamp = sha256(counts.tobytes()+str(gt.dataset).encode()+b''.join(
            Path(__file__).with_name(k+'.py').read_bytes()for k in
            ('paired','audit','view_reserve_effects'))).hexdigest()
    comparisons = [('student','slots',reserve,'student_slots'),('four','slots',reserve,'four_slots'),
                   ('dual','evidence',reserve,'dual_raw'),('dual','evidence',kept,'dual_kept'),
                   ('dual','negative',kept,'dual_kept_negative')]
    totals,detail = [],[]
    cached = {}
    for family in ('context','tight'):
        for arm,variant,root,label in comparisons:
            group = []
            for seed in (3407,3408,3409):
                key = PARENTS[arm].format('rb_'+family+(''if seed==3407 else '_'+str(seed)))
                folder = root/key
                group.append([])
                for k in ('identity',variant):
                    data = samples(folder,k,gt,counts,stamp)
                    rec = read(folder/k/'category.json')
                    for metric in ('AP50_s','AP_s'):
                        check(np.allclose(data[metric][:,0],[rec[n][metric]for n in names],rtol=0,atol=1.e-7),
                              'wrong category order')
                    group[-1].append(data)
            cached[family,label] = group
            for metric in ('AP50_s','AP_s'):
                before,after = ([item[index][metric] for item in group] for index in (0,1))
                old,new = (np.mean([v[:,0] for v in data],axis=0)for data in (before,after))
                for j,k in enumerate(names):
                    detail.append(dict(family=family,method=label,metric=metric,**metadata[k],
                                       baseline=old[j],output=new[j],delta=new[j]-old[j]))
                for scope,mask in [('all',np.ones(len(names),bool)),('at_least_20_scenes',supported)]:
                    diffs,lo,hi = contrast([v[mask] for v in before],[v[mask] for v in after],len(tests))
                    totals.append(dict(family=family,method=label,metric=metric,scope=scope,
                                       categories=int(mask.sum()),baseline=old[mask].mean(),output=new[mask].mean(),
                                       delta=diffs[0],low=lo,high=hi,draws=draws))
    check(len(totals)==40 and len(detail)==300,'incomplete strata')
    table(out/'class_contrasts.csv',totals)
    table(out/'class_results.csv',detail)

    # Direct cost/quality comparisons must use the same source-stratified draws.
    choices = []
    for family in ('context','tight'):
        raw = cached[family,'dual_raw']
        lite = cached[family,'dual_kept']
        for a,b in zip(raw,lite):
            check(all(np.allclose(a[0][m],b[0][m],equal_nan=True) for m in ('AP50_s','AP_s')),
                  'mismatched identity across pipelines')
        choices.append((family+'_kept',family+'_raw',[v[1] for v in lite],[v[1] for v in raw]))
    context = [v[0] for v in cached['context','dual_raw']]
    for label in ('dual_raw','dual_kept'):
        choices.append(('context_identity','tight_'+label.split('_')[1],context,
                        [v[1] for v in cached['tight',label]]))
    differences = []
    for reference,option,left,right in choices:
        for metric in ('AP50_s','AP_s'):
            for scope,mask in [('all',np.ones(len(names),bool)),('at_least_20_scenes',supported)]:
                a,b = ([item[metric][mask] for item in data] for data in (left,right))
                diff,lo,hi = contrast(a,b,len(tests))
                differences.append(dict(reference=reference,option=option,metric=metric,scope=scope,
                                         baseline=np.mean([item[:,0] for item in a]),
                                         output=np.mean([item[:,0] for item in b]),
                                         delta=diff[0],low=lo,high=hi,draws=draws))
    check(len(differences)==16,'incomplete method comparisons')
    table(out/'choice_contrasts.csv',differences)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    for k in ('reserve','kept','out'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--draws',type=int,default=2000)
    run(**vars(cli.parse_args()))
