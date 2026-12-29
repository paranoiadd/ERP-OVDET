"""Compare single models and matched 4k continuations at identical small-object false-alarm budgets."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .operating import BUDGETS, annotation, check, extract, points, read, resample, table
    from .prepare import DEFAULT
except ImportError:
    from operating import BUDGETS, annotation, check, extract, points, read, resample, table
    from prepare import DEFAULT


def cache(root,name,gt,weights,signature):
    info = read(root/name/'audit.json')
    path = root/'froc_cache'/(name+'.npz')
    pin = info['predictions_sha256']
    check(pin==read(root/name/'done.json')['predictions_sha256']
          ==sha256((root/name/'predictions.bbox.json').read_bytes()).hexdigest(),'invalid detections')
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        values = points(*extract(root/name,gt),weights)
        with path.with_suffix('.partial').open('wb') as f:
            np.savez_compressed(f,signature=signature,predictions=pin,**values)
        path.with_suffix('.partial').replace(path)
    with np.load(path,allow_pickle=False) as f:
        check(f['signature'].item()==signature and f['predictions'].item()==pin,'stale FROC cache')
        result = {k:f[k] for k in ('tp','fp','sensitivity','threshold')}
    check(all(p.shape==(len(weights),len(BUDGETS)) for p in result.values()),'unexpected budget count')
    check(np.all(result['fp']<=np.floor(weights.sum(1)[:,None]*np.array(BUDGETS))) and
          np.all(np.diff(result['tp'],axis=1)>=0),'invalid FROC points')
    return result


def compare(metrics,left,right,boot):
    for j,budget in enumerate(BUDGETS):
        a,b = metrics[left],metrics[right]
        change = b['sensitivity'][:,j]-a['sensitivity'][:,j]
        lo,hi = np.percentile(change[boot],(2.5,97.5))
        yield dict(reference=left,candidate=right,fp_per_image=budget,
                   tp_before=a['tp'][0,j],tp_after=b['tp'][0,j],
                   fp_before=a['fp'][0,j],fp_after=b['fp'][0,j],
                   delta_tp=b['tp'][0,j]-a['tp'][0,j],delta_pp=change[0],low=lo,high=hi)


def run(root,recipe):
    cfg = read(recipe)
    names,groups = cfg['jobs'],cfg['seeds']
    check(len(names)==len(set(names)) and not set(groups)&set(names),'repeated run')
    gt = annotation('novel')
    tests,w = resample(gt,2000,'scene')
    signature = sha256(b''.join(Path(__file__).with_name(k+'.py').read_bytes()
                       for k in ('operating','paired','audit','small_froc'))+w.tobytes()+
                       str(gt.dataset).encode()).hexdigest()
    metrics,results = {},[]
    for k in names:
        metrics[k] = cache(root,k,gt,w,signature)
        print(k,metrics[k]['tp'][0].tolist(),flush=True)
    for k,members in groups.items():
        check(len(members)==3 and [read(root/j/'done.json')['job']['seed'] for j in members]==[3407,3408,3409],
              'unpaired 4k runs')
        metrics[k] = {v:np.mean([metrics[j][v] for j in members],axis=0)
                      for v in ('tp','fp','sensitivity')}
    for k,m in metrics.items():
        for j,budget in enumerate(BUDGETS):
            t = m['threshold'][0,j] if k not in groups else np.nan
            results.append(dict(job=k,seeds=3 if k in groups else 1,fp_per_image=budget,
                                tp=m['tp'][0,j],fp=m['fp'][0,j],sensitivity=m['sensitivity'][0,j],
                                threshold=t if np.isfinite(t) else None))
    boot = slice(len(tests),None)
    effects = [r for a,b in cfg['pairs']+cfg['meanPairs'] for r in compare(metrics,a,b,boot)]
    table(root/'small_froc.csv',results)
    table(root/'small_froc_effects.csv',effects)
    print(len(names),'single outputs',len(groups),'averages',len(effects),'paired comparisons')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'small_froc.json')
    run(**vars(cli.parse_args()))
