"""Appearance and Base-context controls for one-stage correction of frozen predictions."""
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
    from .edge_router import TABLE, load
    from .edge_scene import DOMAINS, classification, context
    from .fit_scene_style import classify, observations as appearance
    from .fusion import by_image
    from .local_result import archive
    from .nested_replay import digest
    from .prepare import DEFAULT
    from .scene_style import TYPES, features, load_model
except ImportError:
    from audit import V2, check, read, table
    from edge_audit import predictions
    from edge_controls import close_to, compare, measure
    from edge_regression import SELF, move
    from edge_replay import observations
    from edge_router import TABLE, load
    from edge_scene import DOMAINS, classification, context
    from fit_scene_style import classify, observations as appearance
    from fusion import by_image
    from local_result import archive
    from nested_replay import digest
    from prepare import DEFAULT
    from scene_style import TYPES, features, load_model


METHODS = ('original','base',*TYPES,'own_joint')


def assignment(kind,mode,bands,cues,scene,style):
    if mode=='base':
        return classification(cues,np.array(scene['models'][kind]['classifier']))
    mode = 'joint' if mode=='own_joint' else mode
    z = features(bands,cues,mode)
    return classify(z,style['models'][kind+'_joint' if mode=='joint' else mode])


def coefficients(weights,specialists):
    bank = np.stack([specialists[k] for k in DOMAINS])
    if (bank.shape!=(len(DOMAINS),4,len(SELF)) or weights.ndim!=2 or
            weights.shape[1]!=len(DOMAINS) or not np.isfinite(weights).all() or
            np.any(weights<0.) or not np.allclose(weights.sum(1),1.,rtol=0,atol=1.e-9)):
        raise ValueError('invalid specialist bank or probabilities')
    return np.einsum('nd,dij->nij',weights,bank)


def rectify(rows,obs,indices,mode,assign,scene):
    if mode not in METHODS:
        raise ValueError(mode)
    if mode=='original':
        return list(rows)
    out = list(rows)
    mats = {kind:coefficients(p,scene['models'][kind if mode=='own_joint' else 'teacher']['known'])
            for kind,p in assign.items()}
    for kind,sel,det,x,_,w,h in obs:
        i = rows[sel[0]]['image_id']
        delta = x[:,:len(SELF)]@mats[kind][indices[i]].T
        corrected = move(det,delta,w,h)
        for j,(a,b,c,d) in zip(sel,corrected):
            out[j] = dict(rows[j],bbox=[float(a),float(b),float(c-a),float(d-b)])
    return out


def run(root,recipe,only=None,complete=False,export=(),recheck=False):
    cfg = read(recipe)
    jobs = cfg['jobs']
    check(cfg['parent']==TABLE and (not only or set(only)<=set(jobs)) and not (only and complete)
          and set(export)<=set(TYPES)|{'own_joint'},'invalid study')
    style = load_model(root/'scene_style.json',cfg['model'])
    scene = load(root/'edge_scene.json')
    check(scene['domains']==list(DOMAINS) and style['parent']==TABLE and
          style['base']==scene['base'] and style['novel']==scene['novel'],'incompatible tables')
    images = read(V2/'annotations/val_full.json')['images']
    order = {im['id']:i for i,im in enumerate(images)}
    bands,signature = appearance(root,'val',images)
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('scene_style_replay','edge_controls','edge_replay','edge_regression')})
    path = root/'style_results.csv'
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                key = r['job'],r['method']
                check(key[0] in jobs and key[1] in METHODS and key not in cache and
                      r['model_sha256']==cfg['model'] and r['code_sha256']==code,'changed replay')
                cache[key] = r
    novel = set(scene['novel'])
    for name in only or jobs:
        job = jobs[name]
        src,parent = job['origins'],job['input']
        if not (root/parent/'audit.json').exists():
            check(not (only or complete),'missing input '+parent)
            continue
        rows,obs,meta = observations(root,parent,src,novel,images)
        tag = digest(dict(meta,appearance=signature,reference=name))
        cues = {}
        for kind,reference in src.items():
            groups = by_image(predictions(root,reference))
            cues[kind] = np.stack([context(groups.get(i,np.empty((0,6))),scene['base']) for i in order])
        for method in METHODS:
            key = name,method
            if key in cache:
                check(cache[key]['inputs_sha256']==tag,'different images or predictions')
                if method not in export and not recheck and not (method=='base' and complete):
                    continue
            p = {} if method=='original' else {k:assignment(k,method,bands,z,scene,style) for k,z in cues.items()}
            out = rectify(rows,obs,order,method,p,scene)
            changes = compare(rows,out,novel)
            mx = ''
            if method=='base' and (complete or (root/name/'audit.json').exists()):
                mx = close_to(out,predictions(root,name))
            h = digest(out)
            if key in cache:
                check(h==cache[key]['predictions_sha256'],'different boxes')
            m = measure(out,rows)
            if method in export:
                outname = 'st_'+name[3:]+'_'+method
                saved = archive(root,outname,parent,method,'全图外观与场景边界校准 '+method,out,
                                dict(meta,appearance=signature,model=cfg['model'],code=code),
                                extra_model=meta['extra_model'],external='teacher' in src)
                check(abs(saved['scores']['Novel_AP']-m['Novel_AP'])<1.e-7,'different audit')
            cache[key] = dict(job=name,source=parent,method=method,**m,**changes,
                              teacher=int('teacher' in src),clip=int(parent.startswith('vq_')),
                              control_error=mx,inputs_sha256=tag,model_sha256=cfg['model'],
                              code_sha256=code,predictions_sha256=h)
            print(name,method,*(round(m[k],4) for k in ('AP_s','AP50_s','Novel_AP50','Novel_AP',
                  'small_hits','small_hits75')),flush=True)
            table(path,[cache[k,v] for k in jobs for v in METHODS if (k,v) in cache])
    check(cache and (not complete or len(cache)==len(METHODS)*len(jobs)),'missing replay')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'scene_style.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--export',nargs='+',default=())
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    run(**vars(cli.parse_args()))
