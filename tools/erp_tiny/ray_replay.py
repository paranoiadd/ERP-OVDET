"""Compare center translations, size, flat vs spherical projection, and source of coefficients."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .audit import V2, check, read, table
    from .edge_audit import predictions
    from .edge_controls import compare, measure
    from .edge_replay import observations
    from .edge_router import load as scene_model
    from .edge_scene import context
    from .fit_scene_style import observations as appearance
    from .fusion import by_image
    from .local_result import archive
    from .nested_replay import digest
    from .prepare import DEFAULT
    from .ray_model import MODES, STYLE, basis, correct, load, mix
    from .scene_style import load_model
    from .scene_style_replay import assignment
except ImportError:
    from audit import V2, check, read, table
    from edge_audit import predictions
    from edge_controls import compare, measure
    from edge_replay import observations
    from edge_router import load as scene_model
    from edge_scene import context
    from fit_scene_style import observations as appearance
    from fusion import by_image
    from local_result import archive
    from nested_replay import digest
    from prepare import DEFAULT
    from ray_model import MODES, STYLE, basis, correct, load, mix
    from scene_style import load_model
    from scene_style_replay import assignment


EXTRA = ('own_offset','own_sphere','bands_sphere','reverse','small_center','frozen_area')
STAGES = ('original',*MODES,*EXTRA)


def prepare(rows,obs,order):
    flat = {}
    for kind in sorted({record[0] for record in obs}):
        tensors = []
        for role,sel,det,_,_,w,h in obs:
            if role!=kind:
                continue
            i = order[rows[sel[0]]['image_id']]
            tensors.append((sel,det,np.full(len(det),w),np.full(len(det),h),np.full(len(det),i)))
        flat[kind] = tuple(np.concatenate(t) for t in zip(*tensors))
    return flat


def adjust(rows,obs,p,model,stage):
    if stage not in STAGES:
        raise ValueError(stage)
    out = list(rows)
    if stage=='original':
        return out
    mode = stage if stage in MODES else ('offset' if stage=='own_offset' else 'sphere')
    gate = 'bands' if stage=='bands_sphere' else 'joint'
    for role,(sel,det,w,h,idx) in obs.items():
        expert = role if stage.startswith('own_') else 'teacher'
        bank = model['models'][expert]
        weights = p[role,gate][idx]
        steps = mix(basis(det,w,h,mode),weights,bank[mode])
        if stage=='reverse':
            steps = -steps
        if stage=='small_center':
            # Center-only at <=24 reference px, full sphere at >=48. No GT area filter.
            z = np.minimum((det[:,4]-det[:,2])*1920./w,(det[:,5]-det[:,3])*960./h)
            gate_size = ((48.-z)/24.).clip(0.,1.)[:,None]
            shift = mix(basis(det,w,h,'offset'),weights,bank['offset'])
            steps = shift*gate_size+steps*(1.-gate_size)
        corners = correct(det,w,h,steps)
        for j,(x,y,u,v) in zip(sel,corners):
            out[j] = dict(rows[j],bbox=[float(x),float(y),float(u-x),float(v-y)])
    return out


def key_for(key,stage):
    return 'ray_'+key[3:]+'_'+stage


def run(root,recipe,panel,only=None,complete=False,export=(),recheck=False):
    cfg = read(recipe)
    panel_cfg = cfg['panels'][panel]
    jobs,stages = panel_cfg['jobs'],panel_cfg['methods']
    check(len(jobs)==len(set(jobs)) and len(stages)==len(set(stages)) and set(stages)<=set(STAGES)
          and (not only or set(only)<=set(jobs)) and not (complete and only)
          and set(export)<=set(stages)-{'original','frozen_area','reverse'},'invalid experiment')
    model = load(root/'ray_model.json',cfg['model'])
    style = load_model(root/'scene_style.json',STYLE)
    scene = scene_model(root/'edge_scene.json')
    check(model['domains']==scene['domains'] and model['base']==scene['base'] and
          model['novel']==scene['novel'],'different training classes')
    images = read(V2/'annotations/val_full.json')['images']
    order = {im['id']:i for i,im in enumerate(images)}
    bands,signature = appearance(root,'val',images)
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('ray_replay','scene_style_replay','edge_controls','edge_replay')})
    path = root/('ray_'+panel+'.csv')
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                key = r['job'],r['method']
                check(key[0] in jobs and key[1] in stages and key not in cache and
                      r['model_sha256']==cfg['model'] and r['code_sha256']==code,'changed experiment')
                cache[key] = r
    novel = set(scene['novel'])
    for name in only or jobs:
        job = cfg['jobs'][name]
        src,parent = job['origins'],job['input']
        if not (root/parent/'audit.json').exists():
            check(not (only or complete),'missing input '+parent)
            continue
        rows,obs,meta = observations(root,parent,src,novel,images)
        flat = prepare(rows,obs,order)
        tag = digest(dict(meta,appearance=signature,reference=name))
        p = {}
        for kind,reference in src.items():
            by_img = by_image(predictions(root,reference))
            cues = np.stack([context(by_img.get(i,np.empty((0,6))),scene['base']) for i in order])
            for mode in ('bands','joint'):
                p[kind,mode] = assignment(kind,mode,bands,cues,scene,style)
        for method in stages:
            key = name,method
            if key in cache:
                check(cache[key]['inputs_sha256']==tag,'different images or predictions')
                if method not in export and not recheck:
                    continue
            out = adjust(rows,flat,p,model,method)
            changes = compare(rows,out,novel)
            h = digest(out)
            if key in cache:
                check(h==cache[key]['predictions_sha256'],'changed coordinates')
            m = measure(out,rows,freeze=method=='frozen_area')
            if method=='frozen_area':
                ref = cache[name,'sphere']
                check(h==ref['predictions_sha256'] and all(abs(m[k]-float(ref[k]))<1.e-7
                      for k in ('Novel_AP','Novel_AP50','AP75','small_hits75')),'changed IoU control')
            if method=='original':
                prev = read(root/parent/'audit.json')['scores']
                check(abs(m['Novel_AP']-prev['Novel_AP'])<1.e-7 and
                      abs(m['AP_s']-prev['Novel_AP_s'])<1.e-7,'inconsistent reference')
            if method in export:
                result = archive(root,key_for(name,method),parent,method,'角度偏移与投影校正 '+method,out,
                          dict(meta,appearance=signature,model=cfg['model'],code=code),
                          extra_model=meta['extra_model'],external='teacher' in src)
                check(abs(result['scores']['Novel_AP']-m['Novel_AP'])<1.e-7,'inconsistent archive')
            cache[key] = dict(job=name,source=parent,method=method,**m,**changes,
                              teacher=int('teacher' in src),clip=int(parent.startswith('vq_')),
                              inputs_sha256=tag,model_sha256=cfg['model'],code_sha256=code,predictions_sha256=h)
            print(name,method,*(round(m[k],4) for k in ('AP_s','AP50_s','Novel_AP50','Novel_AP',
                  'small_hits','small_hits75')),flush=True)
            table(path,[cache[k,v] for k in jobs for v in stages if (k,v) in cache])
    check(cache and (not complete or len(cache)==len(stages)*len(jobs)),'incomplete replay')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'ray_views.json')
    cli.add_argument('--panel',choices=('main','transfer','seeds'),default='main')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--export',nargs='+',default=())
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    run(**vars(cli.parse_args()))
