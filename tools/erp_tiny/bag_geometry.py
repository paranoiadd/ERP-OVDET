"""Apply the same frozen top-100 and geometry policies to final matched bag training runs."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .admission_replay import SETTINGS, load_sector, observations, predict
    from .geometry_replay import (DEFAULT, STYLE, RAY, appearance, archive, assignment, by_image,
        check, compare, context, digest, load, load_model, predictions, read, scene_model, shift, table)
except ImportError:
    from admission_replay import SETTINGS, load_sector, observations, predict
    from geometry_replay import (DEFAULT, STYLE, RAY, appearance, archive, assignment, by_image,
        check, compare, context, digest, load, load_model, predictions, read, scene_model, shift, table)


STAGES = ('original','protected','joint','bands')


class StudentGeometry:
    """Run on cached validation image appearance and a single model's ranked output."""
    def __init__(self,root):
        self.model = load(root/'ray_model.json',RAY)
        self.style = load_model(root/'scene_style.json',STYLE)
        self.scene = scene_model(root/'edge_scene.json')
        self.novel = set(self.model['novel'])
        self.images = read(root/'panorama_images.json')
        self.order = {im['id']:j for j,im in enumerate(self.images)}
        self.wh = np.array([(im['width'],im['height']) for im in self.images])
        self.bands,self.signature = appearance(root,'val',self.images)
        check(self.scene['novel']==self.model['novel'] and self.scene['base']==self.model['base'],
              'different taxonomies')

    def refine(self,rows,gates=('joint','bands')):
        grouped = by_image(rows)
        cues = np.stack([context(grouped.get(i,np.empty((0,6))),self.scene['base']) for i in self.order])
        sel = np.array([j for j,r in enumerate(rows) if r['category_id'] in self.novel],int)
        idx = np.array([self.order[rows[j]['image_id']] for j in sel],int)
        det = np.array([[rows[j]['category_id'],rows[j]['score'],*rows[j]['bbox']] for j in sel],float)
        det[:,4:] += det[:,2:4]
        flat = {'student':(sel,det,*self.wh[idx].T,idx)}
        for gate in gates:
            check(gate in ('joint','bands'),'invalid scene input')
            p = {('student',gate):assignment('student',gate,self.bands,cues,self.scene,self.style)}
            revised = shift(rows,flat,p,self.model,'projected' if gate=='joint' else gate)
            compare(rows,revised,self.novel)
            yield gate,revised


def baseline(root,key,rows):
    expected = predictions(root,key)
    check(rows==expected,'failed exact reproduction of '+key)
    return read(root/key/'audit.json')


def entry(key,rec,stage,info):
    result = info['scores']
    stats = info['slices']
    hits = {name:int(round(stats[group]['gt']*stats[group][point]/100.))
            for name,group,point in [('small_hits','coco_small','match50'),
                                    ('small_hits75','coco_small','match75'),('u8_hits','u8','match50')]}
    return dict(job=key,arm=rec['arm'],seed=rec['seed'],stage=stage,
                **{k:result[k] for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP50','Novel_AP',
                                          'Novel_AP75','Base_AP50')},**hits,
                boxes=info['boxes'],predictions_sha256=info['predictions_sha256'])


def run(root,recipe,only=None,complete=False):
    cfg = read(recipe)
    jobs = cfg['jobs']
    check(cfg['model']==RAY and (not only or set(only)<=set(jobs))
          and not (only and complete),'inconsistent experiment')
    plan = {j['id']:j for j in read(root/'plan.json')['queue']}
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('bag_geometry','geometry_replay','admission_replay','student_prior',
                             'nested','admission','quality','fusion','annotation_geometry')})
    mode,sha = load_sector(root/'sector_prior.json','sector',cfg['sector'])
    geo = StudentGeometry(root)
    check(set(mode.novel)==geo.novel,'different novel split')
    summary = []
    for name in only or jobs:
        rec = jobs[name]
        control = rec['control']
        q = plan[name]
        check(q['profile']=='combo_nested_budget_band_joint' and q['source']==rec['source'] and
              q['seed']==rec['seed'] and control==(rec['arm']=='whole'),'unpaired checkpoint')
        source = read(root/name/'audit.json')
        summary.append(entry(name,rec,'original',source))
        bank,meta,native = observations(root,name,plan,geo.images,list(range(1,72)),mode)
        head,counts = predict(bank,mode.novel,SETTINGS['protected'])
        check(len(head)==source['boxes'] and meta['predictions_sha256']==source['predictions_sha256']
              and counts['novel_replacements']==counts['replacements'],'budget or category changed')
        proof = dict(code=code,checkpoint=meta['input_sha256'],geometry=RAY,sector=sha,
                     windows=meta['windows_sha256'],native=native['predictions_sha256'],
                     image=geo.signature,counts=counts)
        for stage,rows in [('protected',head),*geo.refine(head)]:
            key = rec[stage]
            if control:
                info = baseline(root,key,rows)
            else:
                parent = name if stage=='protected' else rec['protected']
                info = archive(root,key,parent,stage,'区域蒸馏后固定选框与几何校正 '+stage,rows,proof)
            check(info['scores']['Base_AP50']==source['scores']['Base_AP50']
                  and info['predictions_sha256']==digest(rows),'Base metric or serialization changed')
            summary.append(entry(key,rec,stage,info))
            r = summary[-1]
            print(key,*(round(r[k],4) for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP','small_hits')),flush=True)
        if not only:
            table(root/'bag_geometry.csv',summary)
    check(len(summary)==len(STAGES)*len(only or jobs),'missing calibration stages')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'bag_geometry.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
