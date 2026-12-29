"""Score frozen geometry corrections on recorded boxes. No parameter fitting at evaluation."""
from argparse import ArgumentParser
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import V2, check, read, table
    from .nested_replay import digest, score
    from .prepare import DEFAULT, native_key
    from .prior_verify import exported
    from .sector_prior import load_table
    from .sector_replay import apply, input_record
    from .shape_prior import load_shape, GROUPS
except ImportError:
    from audit import V2, check, read, table
    from nested_replay import digest, score
    from prepare import DEFAULT, native_key
    from prior_verify import exported
    from sector_prior import load_table
    from sector_replay import apply, input_record
    from shape_prior import load_shape, GROUPS


@dataclass(frozen=True)
class Model:
    sector: object = None
    shape: object = None

    def adjust(self,det,native,w,h):
        out = self.sector.adjust(det,native,w,h) if self.sector else det
        return self.shape.adjust(out,w,h) if self.shape else out.copy()


def parse(method):
    if method in ('none','sector'):
        return method=='sector',None,None
    active = method.startswith('sector_')
    body = method[len('sector_'):] if active else method
    bank,sep,mode = body.partition('_')
    if not sep or bank not in ('teacher','micro') or mode not in GROUPS:
        raise ValueError('invalid geometry ablation')
    return active,bank,mode


def restore(root,method,proof):
    use,bank,mode = parse(method)
    sector = shape = None
    pins = {}
    if use:
        sector,pins['sector'] = load_table(root/'sector_prior.json','sector',proof['sector'])
    if bank:
        path = root/('shape_prior_'+bank+'.json')
        shape,pins[bank] = load_shape(path,mode,proof[bank])
        doc = read(path)
        check(doc['teacher']==bank and all(sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()==v
              for k,v in doc['code'].items()),'calibration training sources changed')
    if sector and shape:
        check(np.array_equal(sector.novel,shape.novel),'incompatible novel classes')
    return Model(sector,shape),pins


def verify_rows(rows,predictions,novel):
    check(len(rows)==len(predictions),'changed row count')
    count = 0
    for x,y in zip(rows,predictions):
        if x==y:
            continue
        check(x['category_id'] in novel and y==dict(x,score=y['score']) and
              0<=y['score']<=1,'changed geometry, category, Base score or order')
        count += 1
    return count


def record(root,images,plan,name,methods,cfg):
    native = native_key(plan[name]['source'])
    meta,rows = input_record(root,name,plan)
    anchor,coarse = input_record(root,native,plan)
    check(anchor['input_sha256']==meta['input_sha256'] and plan[native]['profile']=='native'
          and all(plan[name][k]==plan[native][k] for k in ('seed','source','config')),
          'mismatched detector')
    audit = read(root/name/'audit.json')
    check(audit['predictions_sha256']==meta['predictions_sha256'],'stale baseline')
    novel = set(read(root/'sector_prior.json')['novel'])
    for method in methods:
        model,pins = restore(root,method,cfg['sha256'])
        predictions = rows if method=='none' else exported(apply(images,rows,coarse,model))
        count = verify_rows(rows,predictions,novel)
        check((count==0)==(method=='none'),'no ranked changes')
        sha = digest(predictions)
        report = score(predictions)
        check(report['Base_AP50']==audit['scores']['Base_AP50'],'changed Base ranking')
        if method=='none':
            for k in ('AP_s','AP50_s','Novel_AP50','Novel_AP'):
                field = 'Novel_'+k if k.startswith('AP') else k
                check(abs(report[k]-audit['scores'][field])<1e-7,'different control measurements')
        print(name,method,*(round(report[k],4) for k in ('AP_s','common_AP_s','AP50_s','Novel_AP50','Novel_AP')),
              report['tp122'],report['tp614'],flush=True)
        yield dict(job=name,method=method,**report,changed=count,boxes=len(rows),native=native,
                   seed=plan[name]['seed'],input_sha256=meta['input_sha256'],
                   reference_sha256=meta['predictions_sha256'],native_sha256=anchor['predictions_sha256'],
                   output_sha256=sha,sector_sha256=pins.get('sector',''),
                   shape_sha256=pins.get('micro',pins.get('teacher','')),
                   replay_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def run(root,recipe,panel,only=None,complete=False,recheck=False):
    cfg = read(recipe)
    spec = cfg['panels'][panel]
    jobs,methods = spec['jobs'],spec['methods']
    plan = {j['id']:j for j in read(root/'plan.json')['queue']}
    check(len(jobs)==len(set(jobs)) and set(jobs)<=set(plan) and len(methods)==len(set(methods))
          and methods[0]=='none' and not (complete and only) and (not only or set(only)<=set(jobs)),
          'unexpected geometry panel')
    images = [{k:im[k] for k in ('id','width','height')} for im in read(V2/'annotations/val_full.json')['images']]
    path = root/('shape_'+panel+'.csv')
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                name,method = r['job'],r['method']
                check(name in jobs and method in methods and (name,method) not in cache,
                      'incompatible existing observations')
                _,pins = restore(root,method,cfg['sha256'])
                check(r['sector_sha256']==pins.get('sector','') and r['shape_sha256']==pins.get('micro',pins.get('teacher',''))
                      and r['replay_sha256']==sha256(Path(__file__).read_bytes()).hexdigest(),
                      'geometry script or table changed')
                cache[name,method] = r
    for name in only or jobs:
        if not (root/name/'audit.json').exists():
            check(not (only or complete),'missing detector runs')
            continue
        if any((name,m) in cache for m in methods):
            for src in (name,native_key(plan[name]['source'])):
                meta,_ = input_record(root,src,plan)
                field = 'reference_sha256' if src==name else 'native_sha256'
                check(all(cache[name,m][field]==meta['predictions_sha256'] for m in methods if (name,m) in cache),
                      'recorded predictions changed')
        missing = [m for m in methods if recheck or (name,m) not in cache]
        if not missing:
            continue
        for r in record(root,images,plan,name,missing,cfg):
            key = name,r['method']
            if key in cache:
                check(cache[key]['output_sha256']==r['output_sha256'],'failed to reproduce shape adjustment')
            cache[key] = r
            table(path,[cache[n,m] for n in jobs for m in methods if (n,m) in cache])
    check(cache and (not complete or len(cache)==len(jobs)*len(methods)),'incomplete geometry panel')
    print(panel,len(cache),'verified observations')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'shape_views.json')
    cli.add_argument('--panel',choices=('main','controls','seeds'),default='main')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true',help='repeat completed rows and check the exact prediction digest')
    run(**vars(cli.parse_args()))
