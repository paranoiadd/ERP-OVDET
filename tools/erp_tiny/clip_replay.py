"""CPU replay of a frozen, projected CLIP verifier. No additional detector proposals."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import csv

import numpy as np

try:
    from .admission_replay import measurements
    from .audit import check, read, table
    from .clip_cache import fetch, load_rows, selected
    from .clip_rank import RULES, margin, match_rows, update
    from .clip_text import load as read_text
    from .local_result import archive
    from .nested_replay import digest
    from .prepare import DEFAULT
except ImportError:
    from admission_replay import measurements
    from audit import check, read, table
    from clip_cache import fetch, load_rows, selected
    from clip_rank import RULES, margin, match_rows, update
    from clip_text import load as read_text
    from local_result import archive
    from nested_replay import digest
    from prepare import DEFAULT


def short_side(images,rows):
    # Match integer dimensions after native aspect-preserving resizing.
    shape = {}
    for im in images:
        w,h = im['width'],im['height']
        f = min(1333./w,800./h)
        shape[im['id']] = (int(w*f+.5)/w,int(h*f+.5)/h)
    return np.array([min(a*b for a,b in zip(shape[r['image_id']],r['bbox'][2:])) for r in rows])


def kinds(method):
    rule = RULES[method]
    if not rule.view:
        return ()
    return (rule.view,'erased') if rule.local else (rule.view,)


def parent(root,key):
    images,novel,rows,sha = load_rows(root,key)
    idx = selected(rows,novel)
    return images,rows,idx,[rows[i] for i in idx],sha


def mapped(root,name,inputs,methods,text):
    images,rows,idx,query,sha = parent(root,name)
    needed = sorted(set(m for mode in methods for m in kinds(mode)))
    labels = np.array([r['category_id'] for r in query])
    sources,signals,proof = {},{},{}
    for k in inputs:
        _,_,index,source,ref = parent(root,k)
        sources[k] = source
        cat = np.array([r['category_id'] for r in source])
        for view in needed:
            x = fetch(root,k,view,index,ref)
            info = read(root/'clip_cache'/(k+'.'+view+'.json'))
            proof[k,view] = info['npz_sha256']
            signals[k,view] = margin(x,text,cat)
    tags,ix = match_rows(query,sources)
    scores = np.array([r['score'] for r in query])
    short = short_side(images,query)
    aligned = {}
    for kind in needed:
        z = np.zeros(len(query))
        for k in sources:
            mask = tags==k
            z[mask] = signals[k,kind][ix[mask]]
        aligned[kind] = z
    return rows,idx,sha,(scores,labels,short,aligned),proof


def predict(rows,index,inputs,mode):
    out = list(rows)
    changed = 0
    updated = update(*inputs,mode)
    for j,p in zip(index,updated):
        changed += int(p!=rows[j]['score'])
        out[j] = dict(rows[j],score=float(p))
    return out,changed


def run(root,recipe,panel,only=None,complete=False,recheck=False,export_methods=()):
    cfg = read(recipe)
    jobs,methods = cfg['inputs'],cfg['panels'][panel]
    check(set(methods)<=set(RULES) and set(export_methods)<=set(methods) and
          (not only or set(only)<=set(jobs)) and not (only and complete) and
          not any(RULES[k].permutation for k in export_methods),'invalid CLIP panel')
    text,txt = read_text(root)
    check(txt==cfg['text'],'different text embedding')
    script = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                     for k in ('clip_cache','clip_patch','clip_text','clip_rank','clip_replay')})
    cache = {}
    path = root/('clip_'+panel+'.csv')
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                job,mode = r['job'],r['method']
                check(job in jobs and mode in methods and (job,mode) not in cache and
                      r['reference_sha256']==read(root/job/'audit.json')['predictions_sha256'] and
                      r['code_sha256']==script and r['text_sha256']==txt,'unverified CLIP record')
                cache[job,mode] = r
    for name in only or jobs:
        ready = [m for m in methods if all((root/'clip_cache'/(k+'.'+v+'.json')).exists()
                 for k in jobs[name] for v in kinds(m))]
        if complete or only:
            check(ready==methods,'incomplete crops for '+name)
        todo = [m for m in ready if (name,m) not in cache or recheck or m in export_methods]
        if not todo:
            continue
        rows,index,sha,evidence,proof = mapped(root,name,jobs[name],todo,text)
        original = read(root/name/'audit.json')
        external = read(root/name/'done.json').get('external_teacher',False)
        for method in todo:
            out,changed = predict(rows,index,evidence,method)
            key = name,method
            h = digest(out)
            meta = {k+'.'+v:proof[k,v] for k in jobs[name] for v in kinds(method)}
            if key in cache:
                check(cache[key]['predictions_sha256']==h and cache[key]['features_sha256']==digest(meta),
                      'different verification outcome')
            m = measurements(out,root/name)
            check(len(out)==original['boxes'] and m['Base_AP50']==original['scores']['Base_AP50'],
                  'CLIP changed the count or Base scores')
            if method=='original':
                check(changed==m['gained']==m['lost']==0 and
                      abs(m['Novel_AP50']-original['scores']['Novel_AP50'])<1.e-7,'failed CLIP control')
            if method in export_methods:
                code = 'cp_'+name+'_'+method
                archive(root,code,name,method,'冻结 CLIP 局部复核，'+method,out,
                        dict(text_sha256=txt,code_sha256=script,crop_files=meta),
                        extra_model='CLIP ViT-B/32',external=external)
            cost = len(kinds(method))*len(index)
            print(name,method,'changed',changed,*(round(m[k],3) for k in
                  ('AP_s','common_AP_s','AP50_s','Novel_AP50','Novel_AP','tp122','tp614')),flush=True)
            cache[key] = dict(job=name,method=method,**m,changed=changed,requested_crops=cost,
                              teacher_at_inference=int(external),diagnostic_only=int(RULES[method].permutation),
                              predictions_sha256=h,reference_sha256=sha,text_sha256=txt,
                              features_sha256=digest(meta),code_sha256=script)
            table(path,[cache[k,z] for k in jobs for z in methods if (k,z) in cache])
    check(cache and (not complete or len(cache)==len(methods)*len(jobs)),'incomplete CLIP replay')
    print(panel,len(cache),'CLIP results')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'clip_views.json')
    cli.add_argument('--panel',choices=('score','geometry'),default='score')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    cli.add_argument('--export-methods',nargs='+',choices=tuple(RULES),default=())
    run(**vars(cli.parse_args()))
