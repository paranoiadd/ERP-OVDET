"""Ablate support from a single student's raw views on fixed paired detections."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import gzip
import json
import numpy as np

try:
    from .audit import annotation, check, read, save, table
    from .bag_geometry import predictions
    from .paired import METRICS, resample
    from .view_evidence import VARIANTS, predict
    from .view_reserve_effects import contrast, samples
    from .view_reserve_replay import checksum, metrics
except ImportError:
    from audit import annotation, check, read, save, table
    from bag_geometry import predictions
    from paired import METRICS, resample
    from view_evidence import VARIANTS, predict
    from view_reserve_effects import contrast, samples
    from view_reserve_replay import checksum, metrics


FIELDS = ('Novel_AP50_s','Novel_AP_s','Novel_AP','Novel_AP50','Base_AP50',
          'small_hits','u8_hits','tp122','tp614','gained','lost')


def compare(root,folder,replay,out):
    record = read(folder/'done.json')
    src = record['job']['source']
    check(record['job']['save']=='view_stages' and record['view_stages']==3402,'wrong diagnostic')
    key = 'td_'+src+'_confident'
    anchor = root/key
    home = out/key
    home.mkdir(exist_ok=True,parents=True)
    meta = read(anchor/'done.json')
    audit = read(anchor/'audit.json')
    cache = folder/'view_stages.npz'
    check(record['input_sha256']==meta['input_sha256'] and meta['job']['seed']==record['job']['seed']
          and record['view_stages_sha256']==checksum(cache),'unmatched student')
    inputs = predictions(root,key)
    images = read(root/'panorama_images.json')
    novel = set(read(root/'sector_prior.json')['novel'])
    proof = dict(parent=key,probe=folder.name,source=src,seed=meta['job']['seed'],
                 weights=meta['input_sha256'],input_sha256=meta['predictions_sha256'],
                 images=checksum(root/'panorama_images.json'),novel=sorted(novel),
                 observations=record['view_stages_sha256'],
                 code={k:checksum(Path(__file__).with_name(k+'.py')) for k in
                       ('view_evidence','view_reserve','view_evidence_controls','view_reserve_replay',
                        'scale_complement','nested','audit','operating')})
    marker = home/'proof.json'
    if marker.is_file():
        check(read(marker)==proof,'different test or code, supply an independent output folder')
    else:
        save(marker,proof)
    pending = [k for k in VARIANTS if not (home/k/'metrics.json').is_file()]
    if pending:
        bank = predict(images,novel,inputs,cache,pending)
    verified = []
    for mode in VARIANTS:
        dest = home/mode
        dest.mkdir(exist_ok=True)
        raw = dest/'predictions.json.gz'
        path = dest/'metrics.json'
        if mode in pending:
            rows = bank[mode]
            check(len(rows)==len(inputs),'changed box count')
            for a,b in zip(inputs,rows):
                check(all(a[k]==b[k] for k in ('category_id','bbox','image_id')) and
                      (a['category_id'] in novel or a==b),'a score-only control changed other output fields')
                if mode=='protected':
                    check((a['score']>=.5 and a==b) or (a['score']<.5 and b['score']<=.5),
                          'changed protected high-confidence detections')
            data = json.dumps(rows,separators=(',',':'),allow_nan=False).encode()
            if mode in ('identity','evidence'):
                ref = replay/key/mode/'predictions.json.gz'
                check(checksum(ref)==read(ref.parent/'metrics.json')['sha256'] and
                      data==gzip.decompress(ref.read_bytes()),'prediction-only entry differs from the main study')
            save(raw,gzip.compress(data,compresslevel=2,mtime=0))
            measures = metrics(dest,rows,anchor)
            if mode in ('identity','evidence'):
                old = read(ref.parent/'metrics.json')
                check(all(abs(v-old[k])<1.e-9 for k,v in measures.items()),'re-evaluation mismatch')
            save(path,dict(parent=key,case=mode,seed=meta['job']['seed'],**measures,
                           Base_AP50=audit['scores']['Base_AP50'],boxes=len(rows),sha256=checksum(raw)))
        rec = read(path)
        check(rec['sha256']==checksum(raw) and rec['parent']==key and rec['case']==mode,'changed outputs')
        verified.append(rec)
        table(home/'summary.csv',verified)
        print(key,mode,*(round(rec[k],3)for k in ('Novel_AP50_s','Novel_AP_s','Novel_AP','tp122','tp614')),flush=True)
    return home,verified


def run(root,first,series,replay,out,families,draws,complete):
    gt = annotation('novel')
    tests,counts = resample(gt,draws,'scene')
    stamp = sha256(counts.tobytes()+str(gt.dataset).encode()+b''.join(
            Path(__file__).with_name(k+'.py').read_bytes() for k in
            ('paired','audit','view_reserve_effects'))).hexdigest()
    rows,means,effects = [],[],[]
    for family in families:
        experiments = []
        values = []
        for seed in (3407,3408,3409):
            name = 'probe_rb_'+family+'_stages'+('' if seed==3407 else '_'+str(seed))
            folder = (first if name=='probe_rb_context_stages' else series)/name
            parent = 'td_rb_'+family+('' if seed==3407 else '_'+str(seed))+'_confident'
            if not (replay/parent/'permuted/metrics.json').exists():
                check(not complete,'missing reserve comparison '+name)
                continue
            home,records = compare(root,folder,replay,out)
            check(home.name==parent,'unexpected student')
            rows.extend(dict(family=family,**r) for r in records)
            experiments.append({r['case']:r for r in records})
            values.append({k:samples(home,k,gt,counts,stamp)for k in VARIANTS})
        if len(values)!=3:
            continue
        for k in VARIANTS:
            means.append(dict(family=family,case=k,**{f:float(np.mean([r[k][f]for r in experiments]))
                                                      for f in FIELDS}))
        comparisons = [(k,'identity')for k in VARIANTS if k!='identity']
        comparisons.extend([('evidence',k) for k in ('permuted','uniform','kept','native','protected')])
        for k,ref in comparisons:
            for metric in METRICS:
                a,b = ([v[sel][metric] for v in values]for sel in (ref,k))
                score,lo,hi = contrast(a,b,len(tests))
                effects.append(dict(family=family,case=k,reference=ref,metric=metric,delta=score[0],
                                    low=lo,high=hi,draws=draws,**dict(zip(tests[1:],score[1:]))))
    if complete:
        check(len(rows)==len(VARIANTS)*3*len(families),'incomplete controls')
        for name,data in [('evidence_results',rows),('evidence_means',means),('evidence_contrasts',effects)]:
            table(out/(name+'.csv'),data)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    for k in ('root','first','series','replay','out'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--families',nargs='+',choices=['context','tight'],default=['context','tight'])
    cli.add_argument('--draws',type=int,default=2000)
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
