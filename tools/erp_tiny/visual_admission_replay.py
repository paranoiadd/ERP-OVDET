"""Compare verification before and after Top-100 using identical frozen candidate pools."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .admission_replay import check, detector_rows, digest, exported, measurements, read, table
    from .clip_cache import fetch
    from .clip_pool import unpack
    from .clip_rank import margin
    from .clip_text import load as read_text
    from .local_result import archive
    from .patch_value import load
    from .prepare import DEFAULT
    from .visual_admission import CHOICES, LIMIT, choose, exact, topk
except ImportError:
    from admission_replay import check, detector_rows, digest, exported, measurements, read, table
    from clip_cache import fetch
    from clip_pool import unpack
    from clip_rank import margin
    from clip_text import load as read_text
    from local_result import archive
    from patch_value import load
    from prepare import DEFAULT
    from visual_admission import CHOICES, LIMIT, choose, exact, topk


def evidence(samples, text, vectors):
    classes = np.concatenate([boxes[active,0].astype(int) for _,_,boxes,active,_ in samples])
    gain = np.zeros(len(classes))
    if vectors is not None:
        gain = np.clip(.25*margin(vectors,text,classes),-LIMIT,LIMIT)
    start = 0
    for im,count,boxes,active,_ in samples:
        w,h = im['width'],im['height']
        factor = min(1333./w,800./h)
        scale = np.array([int(w*factor+.5)/w,int(h*factor+.5)/h])
        short = ((boxes[active,4:]-boxes[active,2:4])*scale).min(1)
        fixed = np.setdiff1d(np.arange(count),active,assume_unique=True)
        stop = start+len(active)
        yield (im['id'],boxes,active,fixed,count-len(fixed),
               classes[start:stop],short,gain[start:stop])
        start = stop
    check(start==len(classes),'candidate alignment failure')


def evaluate_pool(bank, method, model, *, batch=4):
    output, queries = [],[]
    requested = changed = added = lazy = rounds = max_requests = 0
    for im,boxes,active,fixed,k,c,short,gain in bank:
        p = boxes[active,1]
        keep,scores,asked = choose(c,p,short,k,method,lambda x:gain[x],model)
        original = topk(p,k)
        fresh = np.setdiff1d(keep,original,assume_unique=True)
        changed += int(len(fresh)>0)
        added += len(fresh)
        requested += len(asked)
        max_requests = max(max_requests,len(asked))
        queries.append([im,active[asked].tolist()])
        if method=='all':
            ids,exact_score,used = exact(p,k,lambda x:gain[x],step=batch)
            check(np.array_equal(keep,ids) and np.array_equal(scores,exact_score),
                  'bounded search differs from exhaustive verification')
            lazy += len(used)
            rounds += (1+(len(used)-k+batch-1)//batch) if k else 0
        selected = active[keep]
        indices = np.sort(np.concatenate((fixed,selected)))
        check(len(indices)==len(fixed)+k<=100,'output count mismatch')
        result = boxes[indices].copy()
        rows = np.searchsorted(indices,selected)
        check(np.array_equal(result[rows],boxes[selected]),'score misalignment')
        frame = exported(im,result)
        for j,value in zip(rows,scores):
            # In the comparison after output selection, only the score has float64 precision.
            frame[j]['score'] = float(value)
        output.extend(frame)
    return detector_rows(output),dict(requests=requested,largest_request=max_requests,
        exact_requests=lazy if method=='all' else '', exact_batches=rounds if method=='all' else '',
        changed_images=changed, replacements=added, request_sha256=digest(queries))


def cross_check(root,parent,mode,m):
    panel = 'main' if parent.startswith('ad_v_') else 'transfer'
    if mode=='after':
        file,other = 'visual_transfer','tangent'
    elif mode=='after4' and panel=='transfer':
        file,other = 'patch_value_transfer','tiny4'
    else:
        return
    path = root/(file+'.csv')
    if not path.exists():
        return
    with path.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['job']==parent and r['method']==other:
                check(all(abs(float(r[k])-float(m[k]))<1.e-7 for k in
                          ('AP_s','AP50_s','Novel_AP50','Novel_AP','Base_AP50')),
                      'score-only control disagrees with '+file)


def balance(cache,jobs):
    for name in jobs:
        for a,b in [('after','equal'),('after4','before4'),('after','equal_value'),
                    ('before4','before4_center'),('before4','before4_value')]:
            if (name,a) in cache and (name,b) in cache:
                left,right = cache[name,a],cache[name,b]
                check(int(left['requests'])==int(right['requests']),'different query budgets')
                if b in ('equal','before4'):
                    check(left['request_sha256']==right['request_sha256'],'different crop list')


def run(root,recipe,only=None,complete=False,recheck=False,export=(),control=False):
    cfg = read(recipe)
    jobs,methods = cfg['jobs'],cfg['methods']
    check(jobs and len(set(jobs))==len(jobs)
          and len(methods)==len(set(methods)) and set(methods)==set(CHOICES)
          and set(export)<=set(methods) and not (control and (complete or export))
          and not (only and complete) and (not only or set(only)<=set(jobs)),'wrong panel')
    text,txt = read_text(root)
    check(txt==cfg['text'],'changed vocabulary or templates')
    model = load(root/'patch_value.json',cfg['selector'],txt)
    code = digest([sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                   for n in ('clip_pool','visual_admission','visual_admission_replay','clip_rank',
                             'patch_value','admission_replay')])
    path = root/'visual_admission.csv'
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                key = r['job'],r['method']
                check(key not in cache and key[0] in jobs and key[1] in methods and
                      r['code_sha256']==code and r['selector_sha256']==cfg['selector'],
                      'unverified admission control')
                cache[key]=r
    for job in only or jobs:
        tag = 'pool_'+job
        feature = root/'clip_cache'/(tag+'.tangent.json')
        if not control and not feature.exists():
            check(not (complete or only),'crop pool missing for '+job)
            continue
        samples,index,info,source = unpack(root,job,cfg['sector'])
        parent = info['source']['parent']
        crops = None if control else fetch(root,tag,'tangent',index,info['npz_sha256'])
        bank = list(evidence(samples,text,crops))
        proof = dict(pool_sha256=info['npz_sha256'],selector_sha256=cfg['selector'],text_sha256=txt,
                     code_sha256=code,parent_sha256=info['source']['protected_sha256'])
        for m in (['original'] if control else methods):
            key = job,m
            record = dict(proof,crops_sha256='' if m=='original' else read(feature)['npz_sha256'])
            if key in cache:
                old = cache[key]
                check(all(old[k]==v for k,v in record.items()),'changed source inputs')
                cross_check(root,parent,m,old)
                if not recheck and not control and m not in export:
                    continue
            rows,stats = evaluate_pool(bank,m,model)
            h = digest(rows)
            if key in cache:
                check(cache[key]['predictions_sha256']==h,'different visual admission outcome')
            check(len(source)==len(rows) and (m!='original' or rows==source),'protected reference failed')
            if m=='after':
                check(stats['requests']==info['protected'],'new quota differs from old count')
            if m=='all':
                check(info['protected']<=stats['exact_requests']<=stats['requests']<=info['novel'],
                      'unexpected exact request count')
            novel = set(model['novel'])
            check([r for r in source if r['category_id'] not in novel]==
                  [r for r in rows if r['category_id'] not in novel],'Base output drift')
            print(job,m,'crops',stats['requests'],'exact',stats['exact_requests'],
                  'changes',stats['replacements'],flush=True)
            if control:
                continue
            metrics = measurements(rows,root/parent)
            cross_check(root,parent,m,metrics)
            if m in export:
                archive(root,'va_'+job+'_'+m,parent,m,'候选截断与局部复核 '+m,rows,
                        dict(**record,requests=stats),extra_model='CLIP ViT-B/32' if m!='original' else '')
            cache[key] = dict(job=job,method=m,**metrics,**stats,pool=info['novel'],
                              kept=info['protected'],predictions_sha256=h,**record)
            balance(cache,jobs)
            table(path,[cache[j,q] for j in jobs for q in methods if (j,q) in cache])
    balance(cache,jobs)
    check(control or (cache and (not complete or len(cache)==len(jobs)*len(methods))),'missing results')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'visual_admission.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--export',nargs='+',choices=tuple(CHOICES),default=())
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    cli.add_argument('--control',action='store_true')
    run(**vars(cli.parse_args()))
