"""Evaluate conditional CLIP evidence. This never reads training images or fits parameters."""
from argparse import ArgumentParser
from pathlib import Path
import csv

import numpy as np

try:
    from .admission_replay import measurements
    from .audit import check, read, table
    from .clip_cache import fetch
    from .clip_rank import margin, match_rows, permutation, update
    from .clip_replay import parent, short_side
    from .clip_text import load as read_text
    from .local_result import archive
    from .nested_replay import digest
    from .prepare import DEFAULT
    from .visual_quality import correction, features, load_model, revise
except ImportError:
    from admission_replay import measurements
    from audit import check, read, table
    from clip_cache import fetch
    from clip_rank import margin, match_rows, permutation, update
    from clip_replay import parent, short_side
    from clip_text import load as read_text
    from local_result import archive
    from nested_replay import digest
    from prepare import DEFAULT
    from visual_quality import correction, features, load_model, revise


METHODS = dict(base=('base_match','text'),base50=('base_match50','text'),
               proxy=('novel_match','text'),proxy50=('novel_match50','text'),
               channels=('novel_match','channels'),joint=('novel_match','joint'),
               joint50=('novel_match50','joint'),shuffle=('novel_match','joint'))
MODES = ('original','tangent',*METHODS)


def evidence(root,key,parents,text):
    images,rows,index,query,sha = parent(root,key)
    labels = np.array([q['category_id'] for q in query])
    raw = np.array([q['score'] for q in query])
    sizes = np.array([q['bbox'] for q in query],float)
    sizes[:,2:] += sizes[:,:2]
    dims = {im['id']:(im['width'],im['height']) for im in images}
    w,h = np.array([dims[q['image_id']] for q in query]).T
    sources,proof,vectors = {},{},{}
    for tag in parents:
        _,_,idx,source,ref = parent(root,tag)
        sources[tag] = source
        vectors[tag] = fetch(root,tag,'tangent',idx,ref)
        proof[tag] = read(root/'clip_cache'/(tag+'.tangent.json'))['npz_sha256']
    tags,indices = match_rows(query,sources)
    visual = np.empty((len(query),512),np.float32)
    for k in parents:
        select = tags==k
        visual[select] = vectors[k][indices[select]]
    short = short_side(images,query)
    x = features(labels,raw,sizes,w,h,visual,text)
    untrained = update(raw,labels,short,dict(tangent=margin(visual,text,labels)),'tangent')
    perm = permutation(labels,short)
    swapped = features(labels,raw,sizes,w,h,visual[perm],text)
    return rows,index,sha,proof,(raw,untrained,labels,x,visual,swapped,perm)


def score(data,model,mode):
    raw,untrained,labels,x,visual,swapped,perm = data
    if mode=='original':
        return raw.copy()
    if mode=='tangent':
        return untrained.copy()
    table,kind = METHODS[mode]
    if mode=='shuffle':
        x,visual = swapped,visual[perm]
    delta = correction(x,visual,labels,model['models'][table],kind)
    return revise(raw,delta)


def run(root,recipe,panel,only=None,complete=False,recheck=False,export_methods=()):
    cfg = read(recipe)
    text,txt = read_text(root)
    model = load_model(root/'visual_quality.json',cfg['model'],txt)
    spec = cfg['panels'][panel]
    jobs,methods = spec['jobs'],spec['methods']
    source = cfg['inputs']
    check(set(methods)<=set(MODES) and set(export_methods)<=set(methods) and
          'shuffle' not in export_methods and (not only or set(only)<=set(jobs)) and
          not (complete and only) and set(jobs)<=set(source) and
          len(jobs)==len(set(jobs)) and len(methods)==len(set(methods)),'incorrect evaluation panel')
    path = root/('visual_'+panel+'.csv')
    code = digest([Path(__file__).with_name(k+'.py').read_text(encoding='utf8')
                   for k in ('visual_replay','visual_quality','clip_rank','clip_replay')])
    existing = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                name,method = row['job'],row['method']
                check(name in jobs and method in methods and (name,method) not in existing and
                      row['model_sha256']==cfg['model'] and row['code_sha256']==code and
                      row['reference_sha256']==read(root/name/'audit.json')['predictions_sha256'],
                      'different verifier trial')
                existing[name,method] = row
    for name in only or jobs:
        if not (root/name/'audit.json').is_file() or not all(
                (root/'clip_cache'/(tag+'.tangent.json')).is_file() for tag in source[name]):
            check(not (only or complete),'missing crop inputs '+name)
            continue
        pending = [m for m in methods if recheck or m in export_methods or (name,m) not in existing]
        if not pending:
            continue
        rows,index,sha,proof,data = evidence(root,name,source[name],text)
        original = read(root/name/'audit.json')
        external = read(root/name/'done.json').get('external_teacher',False)
        check(set(data[2])<=set(model['novel']),'wrong new-class bank')
        for method in pending:
            updated = score(data,model,method)
            out = list(rows)
            for j,p in zip(index,updated):
                out[j] = dict(rows[j],score=float(p))
            key = name,method
            h = digest(out)
            if key in existing:
                check(existing[key]['predictions_sha256']==h and existing[key]['crop_sha256']==digest(proof),
                      'verifier output drift')
            result = measurements(out,root/name)
            check(len(out)==original['boxes'] and result['Base_AP50']==original['scores']['Base_AP50']
                  and (method!='original' or out==rows),
                  'original or protected outputs changed')
            if method=='tangent' and (root/'clip_score.csv').exists():
                with (root/'clip_score.csv').open(encoding='utf-8-sig') as f:
                    control = [r for r in csv.DictReader(f) if (r['job'],r['method'])==key]
                if control:
                    check(all(abs(float(control[0][k])-result[k])<1.e-7 for k in
                          ('Novel_AP50','Novel_AP','AP_s','AP50_s','common_AP_s')),'different text baseline')
            if method in export_methods:
                key_out = 'vq_'+name+'_'+method
                archive(root,key_out,name,method,'CLIP 训练集质量校准，'+method,out,
                        dict(model=cfg['model'],code=code,crop_files=proof),
                        extra_model='CLIP ViT-B/32',external=external)
            existing[key] = dict(job=name,method=method,**result,boxes=len(out),
                                 teacher_at_inference=int(external),requested_crops=0 if method=='original' else len(index),
                                 model_sha256=cfg['model'],code_sha256=code,reference_sha256=sha,
                                 predictions_sha256=h,crop_sha256=digest(proof))
            print(name,method,*(round(result[k],4) for k in ('AP_s','common_AP_s','AP50_s','Novel_AP50','Novel_AP')),
                  result['tp122'],result['tp614'],flush=True)
            table(path,[existing[n,m] for n in jobs for m in methods if (n,m) in existing])
    check(existing and (not complete or len(existing)==len(jobs)*len(methods)),'missing visual measurements')
    print(panel,len(existing),'visually calibrated results')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'visual_views.json')
    cli.add_argument('--panel',choices=('main','transfer','dual'),default='main')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--recheck',action='store_true')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--export-methods',nargs='+',choices=MODES,default=())
    run(**vars(cli.parse_args()))
