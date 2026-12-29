"""Keep a fixed number of visual checks and compare ways to rank the unverified remainder."""
from argparse import ArgumentParser
from pathlib import Path
import csv

import numpy as np

try:
    from .admission_replay import measurements
    from .audit import check, read, table
    from .clip_replay import mapped
    from .clip_text import load as load_text
    from .local_result import archive
    from .nested_replay import digest
    from .patch_value import LIMIT, POLICIES, load, verify
    from .prepare import DEFAULT
except ImportError:
    from admission_replay import measurements
    from audit import check, read, table
    from clip_replay import mapped
    from clip_text import load as load_text
    from local_result import archive
    from nested_replay import digest
    from patch_value import LIMIT, POLICIES, load, verify
    from prepare import DEFAULT


def run(root,recipe,panel,complete=False,export_methods=(),recheck=False):
    cfg = read(recipe)
    text,txt = load_text(root)
    model = load(root/'patch_value.json',cfg['model'],txt)
    methods,jobs = (cfg['panels'][panel][k] for k in ('methods','jobs'))
    check(set(export_methods)<=set(methods)<=set(POLICIES) and set(jobs)<=set(cfg['inputs']) and
          len(set(jobs))==len(jobs) and len(set(methods))==len(methods),'invalid trial panel')
    signature = digest([Path(__file__).with_name(k+'.py').read_text(encoding='utf8')
                        for k in ('patch_value','patch_value_replay','clip_rank','clip_replay')])
    path = root/('patch_value_'+panel+'.csv')
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                key = row['job'],row['method']
                check(key[0] in jobs and key[1] in methods and key not in cache
                      and row['code_sha256']==signature and row['model_sha256']==cfg['model']
                      and row['reference_sha256']==read(root/key[0]/'audit.json')['predictions_sha256'],
                      'invalid prior result')
                cache[key] = row
    for name in jobs:
        parents = cfg['inputs'][name]
        if (not (root/name/'done.json').is_file() or
                not all((root/'clip_cache'/(p+'.tangent.json')).is_file() for p in parents)):
            check(not complete,'missing reference for '+name)
            continue
        pending = [m for m in methods if m in export_methods or recheck or (name,m) not in cache]
        if not pending:
            continue
        rows,index,h,features,proof = mapped(root,name,parents,['tangent'],text)
        score,labels,short,signals = features
        im = np.asarray([rows[j]['image_id'] for j in index])
        parent = read(root/name/'audit.json')
        external = read(root/name/'done.json').get('external_teacher',False)
        fingerprints = {k+'.'+kind:v for (k,kind),v in proof.items()}
        # Simulate the cost with the frozen full cache. No confidence or feature from
        # an unrequested patch enters the decision or the adjustment for its peers.
        def query(ix):
            return np.clip(.25*signals['tangent'][ix],-LIMIT,LIMIT)
        for mode in pending:
            corrected,chosen = verify(im,labels,score,short,model,mode,query)
            count = int(chosen.sum())
            check(count==int(np.minimum(np.unique(im,return_counts=True)[1],POLICIES[mode].budget).sum()),
                  'inconsistent request count')
            out = list(rows)
            for j,p in zip(index,corrected):
                out[j] = dict(rows[j],score=float(p))
            sha = digest(out)
            key = name,mode
            if mode=='tiny4' and panel=='main':
                check(sha==read(root/('k_'+name+'_tiny4')/'done.json')['predictions_sha256'],
                      'original selective verifier changed')
            check(mode!='zero' or out==rows,'zero budget should reproduce detector')
            doc = dict(model_sha256=cfg['model'],code_sha256=signature,reference_sha256=h,
                       predictions_sha256=sha,request_sha256=digest(np.flatnonzero(chosen).tolist()),
                       crops_sha256=digest(fingerprints))
            if key in cache:
                check(all(cache[key][k]==v for k,v in doc.items()),'different trial identity')
            result = measurements(out,root/name)
            check(result['Base_AP50']==parent['scores']['Base_AP50'],'Base changed')
            if mode in export_methods:
                archive(root,'pv_'+name+'_'+mode,name,mode,'训练集估计复核收益，'+mode,out,doc,
                        extra_model='CLIP ViT-B/32' if count else '',external=external)
            cache[key] = dict(job=name,method=mode,**result,crops=count,total=len(index),
                              teacher=int(external),**doc)
            print(name,mode,count,*(round(result[k],3) for k in ('AP_s','common_AP_s','AP50_s',
                  'Novel_AP50','Novel_AP','tp614')),flush=True)
            table(path,[cache[n,m] for n in jobs for m in methods if (n,m) in cache])
    check(cache and (not complete or len(cache)==len(jobs)*len(methods)),'missing crop selection outputs')
    print(panel,len(cache),'selective verification records')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'patch_value.json')
    cli.add_argument('--panel',choices=('main','transfer'),default='main')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    cli.add_argument('--export-methods',nargs='+',choices=tuple(POLICIES),default=())
    run(**vars(cli.parse_args()))
