"""Export standalone routed predictions and check their controls on original-pixel inputs."""
from argparse import ArgumentParser
import csv
import json
from hashlib import sha256
from pathlib import Path

try:
    from .audit import V2, check, read, save, table
    from .edge_audit import predictions
    from .edge_controls import compare,measure
    from .edge_router import TABLE, load, infer
    from .local_result import archive
    from .nested_replay import digest
    from .prepare import DEFAULT
except ImportError:
    from audit import V2, check, read, save, table
    from edge_audit import predictions
    from edge_controls import compare,measure
    from edge_router import TABLE, load, infer
    from local_result import archive
    from nested_replay import digest
    from prepare import DEFAULT


def references(root):
    checks = {}
    for name in ('main','transfer','visual'):
        path = root/('edge_scene_'+name+'.csv')
        if path.exists():
            with path.open(encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    check(r['model_sha256']==TABLE,'unmatched reference parameters')
                    checks[r['job'],r['method']] = r
    return checks


def prepared(root):
    # Export a stripped image index, usable by edge_router.py without any annotations.
    images = [{k:t[k] for k in ('id','width','height')}
              for t in read(V2/'annotations/val_full.json')['images']]
    index = root/'edge_images.json'
    if not index.exists():
        save(index,json.dumps(images).encode())
    raw = read(index)
    reference = raw['images'] if isinstance(raw,dict) else raw
    check(images==reference and len(images)==1228,'image metadata drift')
    return images


def export_one(root,key,job,model,images,code):
    before,policy,origins = job['input'],job['policy'],job['origins']
    prior = read(root/before/'done.json')
    teacher = 'teacher' in origins
    check(bool(prior.get('external_teacher',False))==teacher,'different inference roles')
    rows = predictions(root,before)
    if len(origins)==1 and before in origins.values():
        parents = None
        role = next(iter(origins))
    else:
        parents = {k:predictions(root,v) for k,v in origins.items()}
        role = 'student'
    result = infer(images,rows,model,sources=parents,origin=role,policy=policy)
    changes = compare(rows,result,set(model['novel']))
    digests = {k:read(root/v/'audit.json')['predictions_sha256'] for k,v in origins.items()}
    proof = dict(origins=origins,detectors=digests,table=TABLE,code=code,images=digest(images))
    rec = archive(root,key,before,policy,'场景调整后的边界 '+policy,result,proof,
                  extra_model=prior.get('extra_model',''),external=teacher)
    check(abs(rec['scores']['Base_AP50']-read(root/before/'audit.json')['scores']['Base_AP50'])<1.e-9,
          'changed Base scores')
    metrics = measure(result,rows)
    check(all(abs(rec['scores'][k]-metrics[v])<1.e-7 for k,v in (
        ('Novel_AP','Novel_AP'),('Novel_AP50','Novel_AP50'),('Novel_AP_s','AP_s'),('Novel_AP75','AP75'))),
        'archived scores do not match')
    return dict(job=key,source=before,policy=policy,**metrics,Base_AP50=rec['scores']['Base_AP50'],
                **changes,teacher=int(teacher),clip=int(before.startswith('vq_')),control=0,
                table_sha256=TABLE,code_sha256=code,inputs_sha256=digest(proof),
                predictions_sha256=rec['predictions_sha256'])


def run(root,recipe,only=None,complete=False,recheck=False):
    cfg = read(recipe)
    jobs = cfg['jobs']
    check(cfg['table']==TABLE and (not only or set(only)<=set(jobs)) and not (only and complete),
          'invalid route configuration')
    model = load(root/'edge_scene.json')
    images = prepared(root)
    controls = references(root)
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('edge_router','edge_infer','router_verify','edge_controls')})
    path = root/'router_results.csv'
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                k = row['job']
                info = read(root/k/'done.json')
                check(k in jobs and k not in cache and row['code_sha256']==code and row['table_sha256']==TABLE
                      and row['source']==jobs[k]['input'] and row['policy']==jobs[k]['policy']
                      and row['inputs_sha256']==digest(info['proof']) and info['proof']['origins']==jobs[k]['origins']
                      and info['predictions_sha256']==row['predictions_sha256']==read(root/k/'audit.json')['predictions_sha256']
                      and info['reference_sha256']==read(root/row['source']/'audit.json')['predictions_sha256']
                      and info['proof']['detectors']=={n:read(root/v/'audit.json')['predictions_sha256']
                         for n,v in jobs[k]['origins'].items()},'router result changed')
                cache[k] = row
    for k in only or jobs:
        item = jobs[k]
        if not (root/item['input']/'audit.json').exists():
            check(not (only or complete),'missing previous detection '+item['input'])
            continue
        if k not in cache or recheck:
            out = export_one(root,k,item,model,images,code)
            if k in cache:
                check(cache[k]['predictions_sha256']==out['predictions_sha256'],'changed standalone outputs')
            cache[k] = out
            print(k,*(round(out[x],4) for x in ('AP_s','AP50_s','Novel_AP50','Novel_AP','small_hits75')),
                  flush=True)
        r = cache[k]
        ref = controls.get((item['input'],item['policy']))
        if ref:
            check(all(abs(float(r[j])-float(ref[j]))<1.e-7 for j in ('Novel_AP50','Novel_AP','AP75',
                      'AP_s','common_AP_s','AP50_s','small_hits','small_hits75','tp614')),
                  'standalone and scientific replay differ for '+k)
            r['control']=1
        table(path,[cache[j] for j in jobs if j in cache])
    check(cache and (not complete or len(cache)==len(jobs)),'not all routed samples observed')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'edge_router.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    run(**vars(cli.parse_args()))
