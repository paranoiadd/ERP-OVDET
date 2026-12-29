"""Transfer the same teacher and score recovery to three independently continued student seeds per arm."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from . import anchor_replay as a, geometry_replay as g, teacher_resolution_replay as tr
    from .bag_geometry import StudentGeometry
    from .scale_confidence_replay import variants
    from .teacher_confidence_replay import rescore
except ImportError:
    import anchor_replay as a, geometry_replay as g, teacher_resolution_replay as tr
    from bag_geometry import StudentGeometry
    from scale_confidence_replay import variants
    from teacher_confidence_replay import rescore


def geometry(root,parent,source,geo):
    origins = dict(student=source,teacher='x_teacher')
    rows,obs,proof = g.observations(root,parent,origins,geo.novel,geo.images)
    flat = g.prepare(rows,obs,geo.order)
    weights = {}
    for role,key in origins.items():
        grouped = g.by_image(g.predictions(root,key))
        cues = np.stack([g.context(grouped.get(i,np.empty((0,6))),geo.scene['base']) for i in geo.order])
        weights[role,'bands'] = g.assignment(role,'bands',geo.bands,cues,geo.scene,geo.style)
    revised = g.shift(rows,flat,weights,geo.model,'bands')
    g.compare(rows,revised,geo.novel)
    return revised,dict(proof,appearance=geo.signature,model=g.RAY)


def run(root,recipe,only=None,complete=False):
    cfg = g.read(recipe)
    base = g.read(recipe.with_name(cfg['sources']))
    jobs = list(variants(cfg))
    stages = ['mix','bands','agree','anchor','confident']
    g.check(cfg['teacher']==a.EVAL_TEACHER and cfg['cases']==stages and set(stages)==set(cfg['reference'])
            and (not only or set(only)<=set(jobs)) and not (only and complete),'unexpected teacher series')
    code = g.digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest() for k in
        ('teacher_series','teacher_confidence','teacher_confidence_replay','teacher_resolution',
         'teacher_resolution_replay','geometry_replay','anchor','anchor_replay','sector_prior','fusion')})
    plan = {j['id']:j for j in g.read(root/'plan.json')['queue']}
    geo = StudentGeometry(root)
    classes = [c['name'] for c in g.read(a.V2/'annotations/train_base.json')['categories']]
    teacher = a.expert(root,geo.images,classes)
    observations = g.read(a.EXPERT)['predictions']
    votes = {im['id']:a.view_votes(teacher.get(im['id'],np.empty((0,6))),
                 observations[im['file_name']]['detections']) for im in geo.images}
    tables = {'sector':a.load_table(root/'sector_prior.json','sector',base['sector'])[0]}
    path = root/'teacher_series.csv'
    saved = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                idx = r['base'],r['case']
                g.check(idx[0] in jobs and idx[1] in stages and idx not in saved and r['code']==code,
                        'different prior trial')
                saved[idx] = r
    chosen = list(dict.fromkeys(['student',*(only or jobs)]))
    for key in chosen:
        spec = base['jobs'][key]
        source = spec['budget']
        target = spec['head']
        item = g.read(root/target/'done.json')
        meta,native,data = a.inputs(root,plan,source,teacher,votes,geo.images)
        g.check(item['input_sha256']==meta['input_sha256'] and not item['external_teacher']
                and not item['extra_model'] and item['job']['seed']==meta['job']['seed'],
                'unpaired student weights')
        series = cfg['reference'] if key=='student' else {s:'td_'+key+'_'+s for s in stages}
        def record(stage,parent,rows,proof):
            name = series[stage]
            proof = dict(proof,code=code,source=source,checkpoint=meta['input_sha256'])
            if key=='student':
                g.check(rows==g.predictions(root,name),'3407 reconstruction failed '+stage)
                info = g.read(root/name/'audit.json')
            else:
                info = g.archive(root,name,parent,stage,'同一教师与三种子学生 '+stage,rows,proof,external=True)
            value = info['scores']
            g.check(info['boxes']==len(rows) and g.read(root/name/'done.json')['external_teacher']
                    and (stage=='mix' or value['Base_AP50']==float(saved[key,'mix']['Base_AP50'])),
                    'invalid teacher output')
            details = {}
            for k,slice_name,point in [('small_hits','coco_small','match50'),
                ('small_hits75','coco_small','match75'),('u8_hits','u8','match50')]:
                part = info['slices'][slice_name]
                details[k] = round(part['gt']*part[point]/100.)
            rec = dict(base=key,case=stage,job=name,seed=meta['job']['seed'],source=source,
                       **{k:value[k] for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP50','Novel_AP','Base_AP50')},
                       **details,checkpoint=meta['input_sha256'],input=g.digest(proof),
                       output=info['predictions_sha256'],code=code)
            if (key,stage) in saved:
                g.check(all(str(v)==str(saved[key,stage][k]) for k,v in rec.items()),'different prior record')
            saved[key,stage] = rec
            g.table(path,[saved[j,s] for j in jobs for s in stages if (j,s) in saved])
            print(name,*(round(value[k],4) for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP')),flush=True)
        mixed = a.predict(data,'vote_sector',tables)
        record('mix',source,mixed,dict(teacher=a.EVAL_TEACHER,sector=base['sector'],
               native=native['predictions_sha256'],student=meta['predictions_sha256']))
        calibrated,proof = geometry(root,series['mix'],source,geo)
        record('bands',series['mix'],calibrated,proof)
        pair = dict(dual=series['bands'],student=target)
        rows,cases,proof,extra = tr.inputs(root,pair,geo.novel)
        g.check(not extra and rows==calibrated,'unexpected visual model')
        agree,statistics = tr.process(rows,cases,'agree',geo.novel)
        record('agree',series['bands'],agree,dict(proof,counts=statistics))
        variations,counts = rescore(agree,cases)
        for stage in ('anchor','confident'):
            record(stage,series['agree'],variations[stage],dict(proof,counts=counts))
    g.check(saved and (not complete or len(saved)==len(jobs)*len(stages)),'incomplete transfer')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=g.DEFAULT.parent/'teacher_series.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
