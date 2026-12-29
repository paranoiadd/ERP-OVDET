"""Factor out angular vs planar annotation style from the detector producing each candidate."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .annotation_geometry import RULES, parameters
    from .panorama_calibrate import RAY
    from .ray_replay import (V2, check, read, table, predictions, compare, measure, load, scene_model,
        context, observations, appearance, by_image, archive, digest, DEFAULT, STYLE, basis, correct,
        mix, load_model, assignment, prepare)
except ImportError:
    from annotation_geometry import RULES, parameters
    from panorama_calibrate import RAY
    from ray_replay import (V2, check, read, table, predictions, compare, measure, load, scene_model,
        context, observations, appearance, by_image, archive, digest, DEFAULT, STYLE, basis, correct,
        mix, load_model, assignment, prepare)


OPTIONS = {k:('sphere','joint',k) for k in RULES}
OPTIONS.update(flat=('flat','joint','projected'),bands=('sphere','bands','projected'),
               base=('sphere','base','projected'),fixed_area=('sphere','joint','projected'))
REFERENCE = dict(own='own_sphere',teacher='sphere')


def shift(rows,flat,prob,model,method):
    mode,gate,rule = OPTIONS[method]
    out = list(rows)
    for role,(sel,det,w,h,idx) in flat.items():
        x = basis(det,w,h,mode)
        coeff = parameters(model,role,mode,rule)
        step = mix(x,prob[role,gate][idx],coeff)
        for j,(x1,y1,x2,y2) in zip(sel,correct(det,w,h,step)):
            out[j] = dict(rows[j],bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)])
    return out


def key_for(name,k):
    return 'ag_'+name[3:]+('' if k=='projected' else '_'+k)


def run(root,recipe,panel,only=None,export=(),complete=False):
    spec = read(recipe)
    jobs,methods = (spec['panels'][panel][k] for k in ('jobs','methods'))
    check(spec['model']==RAY and set(methods)<=set(OPTIONS) and
          len(jobs)==len(set(jobs)) and len(methods)==len(set(methods)) and
          set(export)<=set(methods)-{'fixed_area','own','teacher'} and
          (not only or set(only)<=set(jobs)) and not (only and complete),'bad transfer study')
    model = load(root/'ray_model.json',RAY)
    style = load_model(root/'scene_style.json',STYLE)
    scene = scene_model(root/'edge_scene.json')
    images = read(V2/'annotations/val_full.json')['images']
    order = {im['id']:i for i,im in enumerate(images)}
    bands,signature = appearance(root,'val',images)
    version = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                      for k in ('geometry_replay','annotation_geometry','ray_replay','edge_controls')})
    path = root/('geometry_'+panel+'.csv')
    grid = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                cell = row['job'],row['method']
                check(cell not in grid and cell[0] in jobs and cell[1] in methods and row['model_sha256']==RAY
                      and row['code_sha256']==version,'changed transfer experiment')
                grid[cell] = row
    references = {}
    for item in ('main','transfer','seeds'):
        f = root/('ray_'+item+'.csv')
        if f.exists():
            with f.open(encoding='utf-8-sig') as stream:
                for r in csv.DictReader(stream):
                    references[r['job'],r['method']] = r['predictions_sha256']
    novel = set(model['novel'])
    for name in only or jobs:
        job = spec['jobs'][name]
        src,parent = job['origins'],job['input']
        if not (root/parent/'audit.json').exists():
            check(not (only or complete),'missing detection input '+parent)
            continue
        rows,obs,meta = observations(root,parent,src,novel,images)
        flat = prepare(rows,obs,order)
        tag = digest(dict(meta,appearance=signature,reference=name))
        p = {}
        for kind,reference in src.items():
            grouped = by_image(predictions(root,reference))
            cues = np.stack([context(grouped.get(i,np.empty((0,6))),scene['base']) for i in order])
            for mode in ('base','bands','joint'):
                p[kind,mode] = assignment(kind,mode,bands,cues,scene,style)
        for method in methods:
            cell = name,method
            ref = references.get((name,REFERENCE.get(method,'')))
            if complete and method in REFERENCE:
                check(ref is not None,'run ray_replay first')
            if cell in grid:
                check(grid[cell]['inputs_sha256']==tag,'changed parent')
                if ref:
                    check(grid[cell]['predictions_sha256']==ref,'missing reference control')
                    grid[cell]['checked']=1
                if method not in export:
                    continue
            out = shift(rows,flat,p,model,method)
            changes = compare(rows,out,novel)
            h = digest(out)
            if ref:
                check(h==ref,'reference detection mismatch')
            if cell in grid:
                check(h==grid[cell]['predictions_sha256'],'different replay')
            m = measure(out,rows,freeze=method=='fixed_area')
            if method=='fixed_area':
                check(h==grid[name,'projected']['predictions_sha256'],'changed frozen predictions')
            if method in export:
                result = archive(root,key_for(name,method),parent,method,'按标注几何选择边界参数 '+method,
                           out,dict(meta,appearance=signature,model=RAY,code=version),
                           extra_model=meta['extra_model'],external='teacher' in src)
                check(abs(result['scores']['Novel_AP']-m['Novel_AP'])<1.e-7,'archive score mismatch')
            grid[cell] = dict(job=name,source=parent,method=method,**m,**changes,
                              teacher=int('teacher' in src),clip=int(parent.startswith('vq_')),
                              checked=int(bool(ref)),inputs_sha256=tag,model_sha256=RAY,
                              code_sha256=version,predictions_sha256=h)
            print(name,method,*(round(m[k],4) for k in ('AP_s','AP50_s','Novel_AP50','Novel_AP',
                  'small_hits','small_hits75')),flush=True)
            table(path,[grid[k,v] for k in jobs for v in methods if (k,v) in grid])
    check(grid and (not complete or len(grid)==len(jobs)*len(methods)),'incomplete comparison')
    table(path,[grid[k,v] for k in jobs for v in methods if (k,v) in grid])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'annotation_geometry.json')
    cli.add_argument('--panel',choices=('main','transfer','seeds'),default='main')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--export',nargs='+',default=())
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
