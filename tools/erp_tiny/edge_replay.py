"""Transfer Base-only coordinate corrections to Novel boxes, with scores held fixed by default."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

try:
    from .admission_replay import V2, check, digest, measurements, read, table
    from .clip_rank import match_rows
    from .edge_regression import TYPES, apply, correction, design, load_model
    from .fusion import by_image
    from .local_result import archive
    from .prepare import DEFAULT
except ImportError:
    from admission_replay import V2, check, digest, measurements, read, table
    from clip_rank import match_rows
    from edge_regression import TYPES, apply, correction, design, load_model
    from fusion import by_image
    from local_result import archive
    from prepare import DEFAULT


SINGLE = ('original','self','small_self','score_self','joint_self')
DUAL = ('original','self','paired','sphere','small','score','joint','teacher_only','student_only','mean')


def verified(root,name):
    check(re.fullmatch('[a-z][a-z0-9_]{1,59}',name),'invalid parent')
    raw = (root/name/'predictions.bbox.json').read_bytes()
    info = read(root/name/'done.json')
    sha = sha256(raw).hexdigest()
    check(sha==read(root/name/'audit.json')['predictions_sha256']==info['predictions_sha256'],
          'prediction input changed '+name)
    return json.loads(raw),sha,info


def observations(root,job,sources,novel,images):
    rows,sha,meta = verified(root,job)
    extra = bool(meta.get('external_teacher',False))
    check(set(sources)<=set(TYPES) and extra==('teacher' in sources)
          and sources.get('teacher','x_teacher')=='x_teacher','wrong detector protocol')
    grouped,source_sha = {},{}
    for kind,key in sources.items():
        data,source_sha[kind],src = verified(root,key)
        check(bool(src.get('external_teacher',False))==(kind=='teacher'),'wrong reference role')
        grouped[kind] = by_image([r for r in data if r['category_id'] in novel])
    indices = defaultdict(list)
    for j,r in enumerate(rows):
        if r['category_id'] in novel:
            indices[r['image_id']].append(j)
    out = []
    empty = np.empty((0,6))
    for im in images:
        i,w,h = im['id'],im['width'],im['height']
        if not indices[i]:
            continue
        these = [rows[j] for j in indices[i]]
        inputs = {name:pool.get(i,empty) for name,pool in grouped.items()}
        current = by_image(these)[i]
        check(len(these)==len(current),'missing proposal')
        # Recover origin by exact label and coordinates. Scores may already include CLIP or scene cues.
        parents = {}
        for name,det in inputs.items():
            parents[name] = [dict(image_id=i,category_id=int(c),bbox=[x,y,u-x,v-y])
                             for c,_,x,y,u,v in det]
        origin,idx = match_rows(these,parents)
        for kind in inputs:
            pick = np.flatnonzero(origin==kind)
            if not len(pick):
                continue
            raw = inputs[kind]
            partner = inputs.get('teacher' if kind=='student' else 'student',empty)
            x,d = design(raw,partner,w,h)
            sub = idx[pick]
            out.append((kind,np.asarray(indices[i])[pick],current[pick],x[sub],d[sub],w,h))
    assigned = np.concatenate([item[1] for item in out])
    check(len(assigned)==len(set(assigned))==sum(map(len,indices.values())),'lost or repeated detection')
    return rows,out,dict(parent_sha256=sha,source_sha256=source_sha,inputs=sources,
                         extra_model=meta.get('extra_model',''))


def predict(rows,obs,model,mode):
    if mode not in SINGLE+DUAL:
        raise ValueError('unknown geometry control')
    if mode=='original':
        return list(rows),0,0
    new = list(rows)
    moves = changes = 0
    basis = 'self' if mode.endswith('self') else ('sphere' if mode=='sphere' else 'paired')
    refine = mode not in ('score','score_self')
    rerank = mode in ('score','score_self','joint','joint_self')
    for name,indices,det,x,d,w,h in obs:
        if mode.endswith('_only') and mode!=name+'_only':
            continue
        steps,ratio = correction(x,d,basis,model['models'][name][basis])
        if mode=='mean':
            # A fixed half vote with the same cap as learned corrections.
            steps = .5*d[:,:,0]
        adjusted = apply(det,steps,ratio,w,h,refine,rerank,mode in ('small','small_self'))
        for ix,u,v in zip(indices,det,adjusted):
            item = rows[ix].copy()
            if not np.array_equal(u[2:],v[2:]):
                item['bbox'] = [float(v[2]),float(v[3]),float(v[4]-v[2]),float(v[5]-v[3])]
                moves += 1
            if u[1]!=v[1]:
                item['score'] = float(v[1])
                changes += 1
            new[ix] = item
    check((refine or moves==0) and (rerank or changes==0),'wrong ablation')
    return new,moves,changes


def run(root,recipe,panel,only=None,export=(),complete=False,recheck=False):
    cfg = read(recipe)
    jobs = cfg['panels'][panel]
    model = load_model(root/'edge_model.json',cfg['model'])
    novel = set(model['novel'])
    check(tuple(cfg['methods']['single'])==SINGLE and tuple(cfg['methods']['dual'])==DUAL and
          not (only and complete) and (not only or set(only)<=set(jobs)),'invalid geometric study')
    images = read(V2/'annotations/val_full.json')['images']
    code = digest({n:sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                   for n in ('edge_replay','edge_regression','clip_rank','admission_replay')})
    path = root/('edge_'+panel+'.csv')
    cache = {}
    choices = {name:DUAL if len(jobs[name])==2 else SINGLE for name in jobs}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                key = r['job'],r['method']
                check(key not in cache and key[0] in jobs and key[1] in choices[key[0]]
                      and r['model_sha256']==cfg['model'] and r['code_sha256']==code,'unexpected result')
                cache[key] = r
    for job in only or jobs:
        if not (root/job/'audit.json').exists():
            check(not (complete or only),'missing prediction '+job)
            continue
        check(set(export)<=set(choices[job]),'incompatible exports')
        rows,obs,meta = observations(root,job,jobs[job],novel,images)
        tag = digest(meta)
        original = read(root/job/'audit.json')
        for method in choices[job]:
            key = job,method
            if key in cache:
                check(cache[key]['inputs_sha256']==tag,'changed geometry inputs')
                if method not in export and not recheck:
                    continue
            out,moved,changed = predict(rows,obs,model,method)
            h = digest(out)
            check(len(out)==len(rows) and all(
                (r['image_id'],r['category_id'])==(s['image_id'],s['category_id']) and
                (r['category_id'] in novel or r==s) for r,s in zip(rows,out)),'changed labels or Base output')
            if key in cache:
                check(h==cache[key]['predictions_sha256'],'different prediction')
            metrics = measurements(out,root/job)
            check(metrics['Base_AP50']==original['scores']['Base_AP50'] and
                  (method!='original' or out==rows),'base control')
            teacher = 'teacher' in jobs[job]
            if method in export:
                archive(root,'ed_'+job+'_'+method,job,method,'已知类边界校准 '+method,out,
                        dict(meta,model=cfg['model'],code=code),extra_model=meta['extra_model'],external=teacher)
            cache[key] = dict(job=job,method=method,**metrics,moved=moved,changed=changed,
                teacher=int(teacher),model_sha256=cfg['model'],code_sha256=code,
                inputs_sha256=tag,predictions_sha256=h)
            print(job,method,moved,changed,*(round(metrics[k],4) for k in
                  ('AP_s','common_AP_s','AP50_s','Novel_AP50','Novel_AP')),flush=True)
            table(path,[cache[j,k] for j in jobs for k in choices[j] if (j,k) in cache])
    check(cache and (not complete or len(cache)==sum(map(len,choices.values()))),'missing edge trials')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'edge_views.json')
    cli.add_argument('--panel',choices=('single','dual','visual'),default='single')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--export',nargs='+',default=())
    run(**vars(cli.parse_args()))
