"""Separate earlier rejection from an opportunity to rescue a low-ranked detection."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np

try:
    from .admission import SETTINGS, expand, select
    from .audit import V2, annotation, check, evaluate, masks, read, table, validate_rows
    from .box_vote import load_models
    from .fusion import by_image
    from .joint_replay import exported
    from .nested import PROFILES
    from .nested_replay import digest, specs, split_views
    from .operating import points, population
    from .prepare import DEFAULT, native_key
    from .prior_verify import windows
    from .quality import load_table
    from .sector_prior import load_table as load_sector
    from .sector_replay import input_record
    from .source_view_replay import detector_rows
    from .student_prior import adjust
    from .support import classes
except ImportError:
    from admission import SETTINGS, expand, select
    from audit import V2, annotation, check, evaluate, masks, read, table, validate_rows
    from box_vote import load_models
    from fusion import by_image
    from joint_replay import exported
    from nested import PROFILES
    from nested_replay import digest, specs, split_views
    from operating import points, population
    from prepare import DEFAULT, native_key
    from prior_verify import windows
    from quality import load_table
    from sector_prior import load_table as load_sector
    from sector_replay import input_record
    from source_view_replay import detector_rows
    from student_prior import adjust
    from support import classes


def measurements(rows,ref):
    gt = annotation('novel')
    validate_rows(gt,rows)
    metrics,details,ev = evaluate(gt,rows)
    _,meta,_ = classes(gt)
    common = [k for k,r in meta.items() if r['supported']]
    op = points(*population(gt,ev),np.ones((1,len(gt.imgs)),int),budgets=(.1,.5))
    matches = {}
    for item in ev.evalImgs:
        if item is None or item['aRng']!=ev.params.areaRng[0]:
            continue
        for k,id_ in enumerate(item['gtIds']):
            check(id_ not in matches and not item['gtIgnore'][k],'inconsistent GT')
            matches[id_] = item['gtMatches'][0,k]>0
    ids,_,groups = masks(gt)
    hit = np.array([matches[k] for k in ids],bool)
    with np.load(ref/'per_gt.npz',allow_pickle=False) as rec:
        check(np.array_equal(rec['ids'],ids),'small GT changed')
        old = rec['matches'][:,0].astype(bool)
    small = groups['coco_small']
    check(len(small)==2346 and len(groups['u8'])==757,'changed small object cohorts')
    base,_,_ = evaluate(annotation('base'),rows)
    return dict(AP_s=metrics['AP_s'],AP50_s=metrics['AP50_s'],Novel_AP50=metrics['AP50'],Novel_AP=metrics['AP'],
                common_AP_s=np.mean([details[k]['AP_s'] for k in common]),Base_AP50=base['AP50'],
                small_hits=int(hit[small].sum()),gained=int((hit[small]&~old[small]).sum()),
                lost=int((~hit[small]&old[small]).sum()),u8_hits=int(hit[groups['u8']].sum()),
                tp122=op['tp'][0,0],tp614=op['tp'][0,1])


def observations(root,name,plan,images,categories,sector):
    meta,rows = input_record(root,name,plan)
    policy = PROFILES[plan[name]['profile']]
    native = native_key(plan[name]['source'])
    coarse,source = input_record(root,native,plan)
    check(coarse['input_sha256']==meta['input_sha256'] and plan[native]['profile']=='native'
          and all(plan[native][k]==plan[name][k] for k in ('seed','source','config')),
          'different native observation')
    original = by_image(source)
    geometry = specs(images,policy)
    choices = {str(k):[v.geometry for v in values] for k,values in geometry.items()}
    records = windows(root/name,meta,choices)
    details = split_views(records,geometry,categories)
    box,sha = load_models(root/'box_models.json')
    quality,other = load_table(root/'quality.json') if policy.scores else ({},None)
    check(meta['box_sha256']==sha and meta.get('calibration_sha256')==other,'incorrect calibration')
    empty = np.empty((0,6))
    bank,control = [],[]
    for im in images:
        i,w,h = im['id'],im['width'],im['height']
        views = details if policy.has_middle(w,h) else details[-1:]
        raw = [a.get(i,empty) for a in (original,*views)]
        head,extra = expand(policy,raw,w,h,box['flat'],quality.get('repeat'))
        control.extend(exported(i,head))
        joined = np.concatenate((head,extra)).astype(np.float32).astype(float)
        ranked = adjust(sector,joined,raw[0],w,h,zero_based=False).astype(np.float32).astype(float)
        bank.append((i,w,h,len(head),joined,ranked))
    check(rows==control,'frozen head differs from actual student')
    return bank,meta,coarse


def predict(bank,novel,policy):
    out = []
    rescued = novel_rescued = total = images = 0
    for i,w,h,n,raw,ranked in bank:
        det = ranked if policy.sector else raw
        keep = select(det[:n],det[n:],w,h,novel,policy)
        if policy.protected:
            check(np.array_equal(det[keep][~np.isin(det[keep,0],novel)],raw[:n][~np.isin(raw[:n,0],novel)]),
                  'Base rows did not survive')
        out.extend(exported(i,det[keep]))
        total += len(raw)-n
        images += int(len(raw)>n)
        rescued += int(np.sum(keep>=n))
        novel_rescued += int(np.sum(np.isin(det[keep[keep>=n],0],novel)))
    return detector_rows(out),dict(saved_candidates=total,images_with_extra=images,
                                   replacements=rescued,novel_replacements=novel_rescued)


def run(root,recipe,panel,only=None,complete=False,recheck=False):
    plan = {j['id']:j for j in read(root/'plan.json')['queue']}
    cfg = read(recipe)
    spec = cfg['panels'][panel]
    jobs,methods = spec['jobs'],spec['methods']
    check(len(jobs)==len(set(jobs)) and set(jobs)<=set(plan) and set(methods)<=set(SETTINGS)
          and len(methods)==len(set(methods)) and not (only and complete)
          and (not only or set(only)<=set(jobs)),'bad panel')
    sector,sha = load_sector(root/'sector_prior.json','sector',cfg['sector'])
    manifest = read(V2/'annotations/val_full.json')
    images = [{k:im[k] for k in ('id','width','height')} for im in manifest['images']]
    categories = [v['id'] for v in manifest['categories']]
    path = root/('admission_'+panel+'.csv')
    code = digest({n:sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                   for n in ('admission_replay','admission','sector_prior','nested','quality','fusion')})
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                name,mode = r['job'],r['method']
                check(name in jobs and mode in methods and (name,mode) not in cache and r['code_sha256']==code
                      and r['reference_sha256']==read(root/name/'audit.json')['predictions_sha256']
                      and r['sector_sha256']==sha,'invalid prior admission results')
                cache[name,mode] = r
    for name in only or jobs:
        if not (root/name/'audit.json').is_file():
            check(not (only or complete),'missing detector '+name)
            continue
        todo = [k for k in methods if (name,k) not in cache or recheck]
        if not todo:
            continue
        audit = read(root/name/'audit.json')
        bank,meta,coarse = observations(root,name,plan,images,categories,sector)
        for k in todo:
            out,count = predict(bank,sector.novel,SETTINGS[k])
            h = digest(out)
            check((name,k) not in cache or cache[name,k]['output_sha256']==h,'changed output')
            data = measurements(out,root/name)
            check(len(out)==audit['boxes'] and audit['predictions_sha256']==meta['predictions_sha256'],
                  'the per-image budget changed')
            if k=='original':
                check(data['gained']==data['lost']==0 and all(abs(data[r]-audit['scores']['Novel_'+r])<1e-7
                      for r in ('AP_s','AP50_s')),'original measures do not agree')
            if SETTINGS[k].protected:
                check(data['Base_AP50']==audit['scores']['Base_AP50'],'different Base ordering')
            item = dict(job=name,method=k,**data,**count,boxes=len(out),output_sha256=h,
                        reference_sha256=meta['predictions_sha256'],input_sha256=meta['input_sha256'],
                        native_sha256=coarse['predictions_sha256'],windows_sha256=meta['windows_sha256'],
                        code_sha256=code,sector_sha256=sha)
            cache[name,k] = item
            print(name,k,'replaced',count['replacements'],'small',data['small_hits'],data['gained'],data['lost'],
                  *(round(data[a],4) for a in ('AP_s','common_AP_s','Novel_AP50','Base_AP50')),flush=True)
            table(path,[cache[n,m] for n in jobs for m in methods if (n,m) in cache])
    check(cache and (not complete or len(cache)==len(methods)*len(jobs)),'incomplete admission replay')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'admission.json')
    cli.add_argument('--panel',choices=('main','transfer','seeds'),default='main')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    run(**vars(cli.parse_args()))
