"""Use only scene Base detections to choose calibration weights. Metadata controls are separate."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .audit import V2, check, read, table
    from .edge_audit import predictions
    from .edge_controls import close_to, compare, measure
    from .edge_regression import SELF, move
    from .edge_replay import observations
    from .edge_scene import (RULES, DOMAINS, DIAGNOSTIC, adjust, classification, context, load)
    from .fit_edge_scene import sources as manifest
    from .fusion import by_image
    from .local_result import archive
    from .nested_replay import digest
    from .prepare import DEFAULT
except ImportError:
    from audit import V2, check, read, table
    from edge_audit import predictions
    from edge_controls import close_to, compare, measure
    from edge_regression import SELF, move
    from edge_replay import observations
    from edge_scene import (RULES, DOMAINS, DIAGNOSTIC, adjust, classification, context, load)
    from fit_edge_scene import sources as manifest
    from fusion import by_image
    from local_result import archive
    from nested_replay import digest
    from prepare import DEFAULT


MODES = (*RULES,'transfer','soft_transfer','projected','projected_transfer')


def change(det,w,h,x,cue,models,origin,mode,*,domain=None):
    """In transfer mode use teacher coefficients and the active detector's own scene features."""
    if mode not in MODES or (domain is not None)!=(mode in ('known','excluded')):
        raise ValueError('unexpected source hint or mode')
    use = 'teacher' if mode.endswith('transfer') else origin
    params = models[use]
    if mode.startswith('projected'):
        classifier = np.asarray(models[origin]['classifier'])
        proba = classification(cue[None,:],classifier)[0]
        # Training cohorts derived from angular annotations vs ordinary image-plane rectangles.
        weight = sum(proba[DOMAINS.index(k)] for k in ('pandora','indoor'))
        delta = x[:,:len(SELF)]@np.asarray(params['pooled']).T
        return move(det,weight*delta,w,h)
    if mode=='soft_transfer':
        params = dict(params,classifier=models[origin]['classifier'])
    rule = {'transfer':'pooled','soft_transfer':'soft'}.get(mode,mode)
    return adjust(det,w,h,x,cue,params,rule,diagnostic_source=domain)


def apply(rows,obs,context_map,model,mode):
    if mode=='original':
        return list(rows)
    labels = manifest('val') if mode in ('known','excluded') else None
    result = list(rows)
    for kind,indices,det,x,_,w,h in obs:
        i = rows[indices[0]]['image_id']
        corrected = change(det,w,h,x,context_map[kind,i],model['models'],kind,mode,
                           domain=None if labels is None else labels[i])
        for idx,(x1,y1,x2,y2) in zip(indices,corrected):
            result[idx] = dict(rows[idx],bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)])
    return result


def run(root,recipe,panel,only=None,complete=False,recheck=False,export=()):
    cfg = read(recipe)
    jobs,methods = (cfg['panels'][panel][k] for k in ('jobs','methods'))
    check(len(set(jobs))==len(jobs) and len(set(methods))==len(methods) and set(methods)<=set(MODES)
          and set(export)<=set(methods)-set(DIAGNOSTIC)-{'original'}
          and (not only or set(only)<=set(jobs)) and not (only and complete),'invalid recipe')
    model = load(root/'edge_scene.json',cfg['model'])
    images = read(V2/'annotations/val_full.json')['images']
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('edge_scene','edge_scene_replay','edge_controls','edge_replay')})
    path = root/('edge_scene_'+panel+'.csv')
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                k = row['job'],row['method']
                check(k not in cache and k[0] in jobs and k[1] in methods and
                      row['model_sha256']==cfg['model'] and row['code_sha256']==code,
                      'different calibration study')
                cache[k] = row
    novel = set(model['novel'])
    for job in only or jobs:
        if not (root/job/'audit.json').is_file():
            check(not (only or complete),'incomplete job '+job)
            continue
        src = cfg['inputs'][job]
        rows,obs,meta = observations(root,job,src,novel,images)
        tag = digest(meta)
        cues = {}
        for kind,parent in src.items():
            data = by_image(predictions(root,parent))
            for im in images:
                i = im['id']
                cues[kind,i] = context(data.get(i,np.empty((0,6))),model['base'])
        for method in methods:
            key = job,method
            if key in cache:
                check(cache[key]['inputs_sha256']==tag,'changed inputs')
                if not recheck and method not in export:
                    continue
            found = apply(rows,obs,cues,model,method)
            changes = compare(rows,found,novel)
            h = digest(found)
            if key in cache:
                check(h==cache[key]['predictions_sha256'],'unexpected corrections')
            if method=='pooled' and (root/('ed_'+job+'_self')/'audit.json').exists():
                close_to(found,predictions(root,'ed_'+job+'_self'))
            m = measure(found,rows)
            if method in export:
                archive(root,'es_'+job+'_'+method,job,method,'按已知类场景信息修正边界 '+method,found,
                        dict(meta,model=cfg['model'],code=code),extra_model=meta['extra_model'],
                        external='teacher' in src)
            cache[key] = dict(job=job,method=method,**m,**changes,diagnostic=int(method in DIAGNOSTIC),
                external_teacher=int('teacher' in src),inputs_sha256=tag,model_sha256=cfg['model'],
                code_sha256=code,predictions_sha256=h)
            print(job,method,*(round(m[k],3) for k in ('AP_s','common_AP_s','AP50_s','Novel_AP50',
                                                      'Novel_AP','small_hits','small_hits75')),flush=True)
            table(path,[cache[j,k] for j in jobs for k in methods if (j,k) in cache])
    check(cache and (not complete or len(cache)==len(methods)*len(jobs)),'incomplete calibrations')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'edge_scene.json')
    cli.add_argument('--panel',choices=('main','transfer','visual'),default='main')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--export',nargs='+',default=())
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    run(**vars(cli.parse_args()))
