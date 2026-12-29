"""Validate the lightweight kept-view scorer on historical predictions, with fixed Base rows."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import gzip
import json
import numpy as np

try:
    from . import solid_angle as sphere
    from .audit import annotation, check, read, save, table
    from .bag_geometry import predictions
    from .paired import METRICS, resample
    from .view_evidence_controls import FIELDS
    from .view_kept import MODES, predict
    from .view_reserve_effects import samples, contrast
    from .view_reserve_replay import checksum, metrics
except ImportError:
    import solid_angle as sphere
    from audit import annotation, check, read, save, table
    from bag_geometry import predictions
    from paired import METRICS, resample
    from view_evidence_controls import FIELDS
    from view_kept import MODES, predict
    from view_reserve_effects import samples, contrast
    from view_reserve_replay import checksum, metrics


def process(root,out,family,seed):
    tail = '' if seed==3407 else '_'+str(seed)
    src = 'rb_'+family+tail
    key = 'td_'+src+'_confident'
    name = 'yb_'+family+'_band_joint'+tail
    coarse = src+'_check'
    head = read(root/key/'done.json')
    original = read(root/key/'audit.json')
    meta = read(root/name/'done.json')
    source = read(root/coarse/'done.json')
    windows = root/name/'windows.npz'
    check(meta['input_sha256']==source['input_sha256']==head['input_sha256'] and
          meta['job']['seed']==source['job']['seed']==head['job']['seed']==seed and
          meta['job']['profile']=='combo_nested_budget_band_joint' and
          checksum(windows)==meta['windows_sha256'],'unaligned views')
    home = out/key
    home.mkdir(parents=True,exist_ok=True)
    images = read(root/'panorama_images.json')
    novel = set(read(root/'sector_prior.json')['novel'])
    rows,base = predictions(root,key),predictions(root,coarse)
    proof = dict(parent=key,seed=seed,checkpoint=head['input_sha256'],native=source['predictions_sha256'],
                 views=meta['windows_sha256'],anchor=head['predictions_sha256'],novel=sorted(novel),
                 images=checksum(root/'panorama_images.json'),code={k:checksum(Path(__file__).with_name(k+'.py'))
                 for k in ('view_kept','view_kept_study','view_evidence','view_reserve','view_reserve_replay',
                           'scale_complement','nested','audit','operating')})
    marker = home/'proof.json'
    if marker.exists():
        check(proof==read(marker),'study definition changed')
    else:
        save(marker,proof)
    pending = [k for k in MODES if not (home/k/'metrics.json').exists()]
    if pending:
        with np.load(windows,allow_pickle=False) as z:
            outputs = predict(images,novel,rows,base,z['rows'],pending)
    results = {}
    for mode in MODES:
        folder = home/mode
        folder.mkdir(exist_ok=True)
        f = folder/'metrics.json'
        raw = folder/'predictions.json.gz'
        if mode in pending:
            new = outputs[mode]
            check(len(new)==len(rows),'missing boxes')
            for a,b in zip(rows,new):
                check(all(a[k]==b[k] for k in ('bbox','category_id','image_id')) and
                      (a['category_id'] in novel or a==b),'changed geometry, labels, or Base score')
                if mode=='protected':
                    check((a['score']>=.5 and a==b) or (a['score']<.5 and b['score']<=.5),'changed strong slots')
            if mode=='identity':
                check(rows==new,'identity changed')
            data = json.dumps(new,separators=(',',':'),allow_nan=False).encode()
            save(raw,gzip.compress(data,compresslevel=2,mtime=0))
            scores = metrics(folder,new,root/key)
            if mode=='identity':
                check(all(abs(v-original['scores'][k])<1.e-9 for k,v in scores.items() if k.startswith('Novel_')),
                      'score reproduction failed')
            save(f,dict(parent=key,case=mode,seed=seed,**scores,Base_AP50=original['scores']['Base_AP50'],
                        boxes=len(new),sha256=checksum(raw),output=sha256(data).hexdigest()))
        rec = read(f)
        check(rec['case']==mode and rec['parent']==key and rec['sha256']==checksum(raw),'changed predictions')
        results[mode] = rec
        print(key,mode,*(round(rec[k],3) for k in ('Novel_AP50_s','Novel_AP_s','Novel_AP','tp122','tp614')),
              flush=True)
        table(home/'summary.csv',list(results.values()))
    return home,results


def run(root,out,draws,summary_only):
    gt = annotation('novel')
    tests,counts = resample(gt,draws,'scene')
    stamp = sha256(counts.tobytes()+str(gt.dataset).encode()+b''.join(
            Path(__file__).with_name(k+'.py').read_bytes() for k in
            ('paired','audit','view_reserve_effects'))).hexdigest()
    angular = sphere.strict_ground(gt,'angular_sphere')
    keep = np.array([i in angular.imgs for i in sorted(gt.imgs)])
    weights = np.vstack([counts[:1,keep],counts[len(tests):,keep]])
    check(len(angular.imgs)==870 and sum(a['area']<=1024. for a in angular.anns.values())==1019,
          'different spherical subset')
    code = stamp+checksum(Path(sphere.__file__))
    rows,means,effects = [],[],[]
    for family in ('context','tight'):
        experiments = []
        for seed in (3407,3408,3409):
            home,results = process(root,out,family,seed)
            experiments.append((home,results))
            rows.extend(dict(family=family,**rec)for rec in results.values())
        for k in MODES:
            means.append(dict(family=family,case=k,**{f:float(np.mean([result[k][f] for _,result in experiments]))
                                                      for f in FIELDS}))
        table(out/'kept_results.csv',rows)
        table(out/'kept_means.csv',means)
        if summary_only:
            continue
        scores = {}
        for k in MODES:
            scores[k] = []
            for home,results in experiments:
                pixel = samples(home,k,gt,counts,stamp)
                rec = results[k]
                raw = gzip.decompress((home/k/'predictions.json.gz').read_bytes())
                check(sha256(raw).hexdigest()==rec['output'],'wrong decompressed predictions')
                subset = [r for r in json.loads(raw) if r['image_id'] in angular.imgs]
                spherical = sphere.evaluate(out,home.name+'_'+k,angular,'angular_sphere',subset,
                                            rec['sha256'],weights,code)
                scores[k].append((pixel,spherical))
        pairs = [(k,'identity') for k in MODES if k!='identity']+[('evidence','permuted')]
        for k,ref in pairs:
            for metric in METRICS:
                a,b = ([v[0][metric] for v in scores[sel]] for sel in (ref,k))
                pts,low,high = contrast(a,b,len(tests))
                effects.append(dict(family=family,case=k,reference=ref,scope='pixel',metric=metric,
                                    baseline=float(np.mean([v[:,0] for v in a])),
                                    output=float(np.mean([v[:,0] for v in b])),
                                    delta=pts[0],low=low,high=high,draws=draws))
                before,after = (np.mean([v[1][metric] for v in scores[sel]],axis=0) for sel in (ref,k))
                diffs = after-before
                low,high = np.percentile(diffs[1:],[2.5,97.5])
                effects.append(dict(family=family,case=k,reference=ref,scope='angular_sphere',metric=metric,
                                    baseline=before[0],output=after[0],delta=diffs[0],low=low,high=high,draws=draws))
        table(out/'kept_contrasts.csv',effects)
    check(len(rows)==len(MODES)*6 and (summary_only or len(effects)==len(MODES)*12),'incomplete study')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--draws',type=int,default=2000)
    cli.add_argument('--summary-only',action='store_true')
    run(**vars(cli.parse_args()))
