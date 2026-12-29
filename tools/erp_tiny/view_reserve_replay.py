"""Audit late-view rescue without fitting on validation annotations or changing Base rows."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import gzip
import json
import time

import numpy as np

try:
    from .admission_replay import load_sector, adjust, native_key
    from .audit import annotation, check, evaluate, masks, one, read, save, table, validate_rows
    from .bag_geometry import StudentGeometry, by_image, predictions
    from .nested import PROFILES
    from .operating import points, population
    from .scale_complement_replay import row
    from .view_reserve import CASES, PARAMS, candidate_pool, proposals, select, support
    from .view_stage_report import unpack
except ImportError:
    from admission_replay import load_sector, adjust, native_key
    from audit import annotation, check, evaluate, masks, one, read, save, table, validate_rows
    from bag_geometry import StudentGeometry, by_image, predictions
    from nested import PROFILES
    from operating import points, population
    from scale_complement_replay import row
    from view_reserve import CASES, PARAMS, candidate_pool, proposals, select, support
    from view_stage_report import unpack


SECTOR = '7081cf2ec529a08fefdb3835d26201ec0a684cf5e74706cc9a8a9a67a1485e54'
EMPTY = np.empty((0,6))
PARENTS = {'student':'ag_{}_bands','four':'sc_{}_boxes','dual':'td_{}_confident'}


def checksum(path):
    h = sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(4<<20),b''):
            h.update(data)
    return h.hexdigest()


def stage_inputs(root,folder,geo):
    meta = read(folder/'done.json')
    job = meta['job']
    source = job['source']
    seed = job['seed']
    check(seed in (3407,3408,3409) and source in ('rb_'+k+('' if seed==3407 else '_'+str(seed))
          for k in ('context','tight')) and job['profile']=='combo_nested_budget_band_joint'
          and job['save']=='view_stages' and job['id']==folder.name,'unknown probe')
    key = 'yb_'+source.split('_')[1]+'_band_joint'+('' if seed==3407 else '_'+str(seed))
    orig = read(root/key/'done.json')
    native = native_key(source)
    check(orig['input_sha256']==meta['input_sha256']==read(root/native/'done.json')['input_sha256']
          and all(orig['job'][k]==job[k] for k in ('profile','seed','source','config'))
          and orig['windows_sha256']==meta['windows_sha256']==checksum(folder/'windows.npz')
          and orig['predictions_sha256']==meta['predictions_sha256']==checksum(folder/'predictions.bbox.json')
          and meta['view_stages']==3402 and checksum(folder/'view_stages.npz')==meta['view_stages_sha256'],
          'stage capture changed outputs, checkpoint, geometry or data')
    base = by_image(predictions(root,native))
    policy = PROFILES[job['profile']]
    prior,_ = load_sector(root/'sector_prior.json','sector',SECTOR)
    check(set(prior.novel)==geo.novel,'different vocabulary')
    views = defaultdict(list)
    with np.load(folder/'view_stages.npz',allow_pickle=False) as z:
        for (i,*rect),stage in unpack(z):
            i = int(i)
            w,h = geo.wh[geo.order[i]]
            if rect[0]<0:
                check(not views[i] and tuple(rect)==(-1,0,0,0),'native must precede its strips')
                spec = None
                native_rows = base.get(i,EMPTY)
                check(native_rows.shape==stage['kept'].shape and np.allclose(native_rows,stage['kept'],
                      rtol=1.e-6,atol=5.e-4),'native cache inconsistent')
            else:
                specs = policy.specs(w,h)
                check(1<=len(views[i])<=len(specs),'different number of detail views')
                spec = specs[len(views[i])-1]
                check(list(rect)==spec.geometry,'unexpected strip geometry')
            views[i].append((stage,spec))
    check(set(views)==set(geo.order) and len(views)==1228,'incomplete views')
    fresh = []
    for i in geo.order:
        w,h = geo.wh[geo.order[i]]
        check(len(views[i])==1+len(policy.specs(w,h)),'incomplete image')
        tail = np.concatenate([proposals(stage,spec,prior.novel) for stage,spec in views[i]])
        if len(tail):
            calibrated = adjust(prior,tail,base.get(i,EMPTY),w,h,zero_based=False)
            fresh.extend(row(i,b) for b in calibrated)
    check(fresh,'empty candidate pool')
    adjusted = dict(geo.refine(fresh,('bands',)))['bands']
    return meta,views,by_image(adjusted)


def build(rows,geo,views,tails,modes):
    slots = defaultdict(list)
    for j,r in enumerate(rows):
        if r['category_id'] in geo.novel:
            slots[r['image_id']].append(j)
    heads = by_image([r for r in rows if r['category_id'] in geo.novel])
    results = {key:list(rows) for key in modes}
    counts = {key:0 for key in modes}
    for i,indices in slots.items():
        w,h = geo.wh[geo.order[i]]
        head = heads[i]
        check(len(indices)==len(head),'unusable anchor')
        pool = candidate_pool(head,tails.get(i,EMPTY),w,h)
        evidence = support(pool,views[i],w,h)
        for mode in modes:
            out,added = select(pool,len(head),evidence,mode,i)
            counts[mode] += added
            check(len(out)==len(head) and np.isin(out[:,0],list(geo.novel)).all(),'different output budget')
            for k,a,b in zip(indices,head,out):
                if not np.array_equal(a,b):
                    if np.array_equal(a[2:],b[2:]) and a[0]==b[0]:
                        results[mode][k] = dict(rows[k],score=float(b[1]))
                    else:
                        results[mode][k] = row(i,b)
    if 'identity' in results:
        check(results['identity']==rows,'control changed')
    return results,counts


def metrics(path,rows,prior):
    gt = annotation('novel')
    validate_rows(gt,rows)
    scores,classes,ev = evaluate(gt,rows)
    ids,_,groups = masks(gt)
    op = points(*population(gt,ev),np.ones((1,len(gt.imgs)),int),budgets=(.1,.5))
    hit = {}
    for item in ev.evalImgs:
        if item is not None and item['aRng']==ev.params.areaRng[0]:
            for j,k in enumerate(item['gtIds']):
                check(k not in hit and not item['gtIgnore'][j],'unexpected COCO match')
                hit[k] = item['gtMatches'][0,j]>0
    matched = np.array([hit[k] for k in ids],bool)
    with np.load(prior/'per_gt.npz',allow_pickle=False)as pin:
        check(np.array_equal(ids,pin['ids']),'different annotations')
        old = pin['matches'][:,0].astype(bool)
    small = groups['coco_small']
    np.savez_compressed(path/'matches.npz',ids=ids,hit=matched)
    save(path/'category.json',classes)
    return dict(Novel_AP=scores['AP'],Novel_AP50=scores['AP50'],Novel_AP_s=scores['AP_s'],
                Novel_AP50_s=scores['AP50_s'],Novel_AP75=scores['AP75'],
                small_hits=int(matched[small].sum()),u8_hits=int(matched[groups['u8']].sum()),
                gained=int((matched[small]&~old[small]).sum()),lost=int((~matched[small]&old[small]).sum()),
                tp122=int(op['tp'][0,0]),tp614=int(op['tp'][0,1]))


def run(root,folder,out,parents,modes):
    check(len(set(parents))==len(parents) and set(parents)<=set(PARENTS) and
          len(set(modes))==len(modes) and set(modes)<=set(CASES),'invalid selection')
    out.mkdir(exist_ok=True,parents=True)
    start = time.monotonic()
    geo = StudentGeometry(root)
    meta,views,tails = stage_inputs(root,folder,geo)
    job = meta['job']
    print(job['id'],len(views),'panoramas,',sum(map(len,tails.values())),'late candidates',flush=True)
    code = {n:checksum(Path(__file__).with_name(n+'.py')) for n in
            ('view_reserve','view_reserve_replay','view_stage_report','scale_complement',
             'bag_geometry','geometry_replay','student_prior','sector_prior','fusion','audit')}
    for arm in parents:
        parent = PARENTS[arm].format(job['source'])
        reference = root/parent
        orig = read(reference/'done.json')
        info = read(reference/'audit.json')
        check(orig['input_sha256']==meta['input_sha256'] and orig['job']['seed']==job['seed'],
              'parent and probe use different weights')
        rows = predictions(root,parent)
        before = [r for r in rows if r['category_id'] not in geo.novel]
        proof = dict(arm=arm,parent=parent,probe=job['id'],seed=job['seed'],checkpoint=meta['input_sha256'],
                     inputs=orig['predictions_sha256'],stages=meta['view_stages_sha256'],params=PARAMS,
                     sector=SECTOR,geometry=geo.signature,code=code)
        home = out/parent
        home.mkdir(exist_ok=True)
        if (home/'proof.json').exists():
            check(proof==read(home/'proof.json'),'source or method changed, use a new output directory')
        else:
            save(home/'proof.json',proof)
        needed = [m for m in modes if not (home/m/'metrics.json').is_file()]
        if needed:
            candidates,swaps = build(rows,geo,views,tails,needed)
        report = []
        for mode in modes:
            dest = home/mode
            dest.mkdir(exist_ok=True)
            summary = dest/'metrics.json'
            raw = dest/'predictions.json.gz'
            if mode in needed:
                new = candidates[mode]
                check(len(rows)==len(new) and before==[r for r in new if r['category_id'] not in geo.novel],
                      'changed Base predictions or row count')
                save(raw,gzip.compress(json.dumps(new,separators=(',',':'),allow_nan=False).encode(),
                                       compresslevel=2,mtime=0))
                outcome = metrics(dest,new,reference)
                if mode=='identity':
                    check(all(abs(info['scores'][k]-outcome[k])<1.e-8 for k in outcome if k.startswith('Novel_'))
                          and not outcome['gained'] and not outcome['lost'],'failed exact baseline')
                rec = dict(parent=parent,case=mode,seed=job['seed'],swaps=swaps[mode],
                           **outcome,Base_AP50=info['scores']['Base_AP50'],boxes=len(new),sha256=checksum(raw))
                save(summary,rec)
            rec = read(summary)
            check(rec['sha256']==checksum(raw) and rec['parent']==parent and rec['case']==mode,'stale replay')
            report.append(rec)
            print(parent,mode,*(round(rec[k],3)for k in ('Novel_AP50_s','Novel_AP_s','Novel_AP',
                  'small_hits','u8_hits','tp122','tp614','swaps')),round(time.monotonic()-start,1),flush=True)
            table(home/'summary.csv',report)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--parents',nargs='+',choices=PARENTS,default=['student'])
    cli.add_argument('--modes',nargs='+',choices=CASES,default=CASES)
    run(**vars(cli.parse_args()))
