"""Source diagnostics and COCO checks on already archived outputs. Labels enter only here."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

try:
    from .audit import V2, annotation, check, masks, read, table
    from .edge_audit import predictions, standard
    from .edge_controls import compare
    from .edge_router import load
    from .edge_scene import DOMAINS
    from .fit_edge_scene import sources
    from .prepare import DEFAULT
except ImportError:
    from audit import V2, annotation, check, masks, read, table
    from edge_audit import predictions, standard
    from edge_controls import compare
    from edge_router import load
    from edge_scene import DOMAINS
    from fit_edge_scene import sources
    from prepare import DEFAULT


def indicators(root,job,ids,small):
    with np.load(root/job/'per_gt.npz',allow_pickle=False) as f:
        check(np.array_equal(f['ids'],ids),'different annotation order')
        hits = f['matches']
    check(hits.shape==(len(ids),2) and np.isin(hits,[0,1]).all(),'invalid match file')
    before = read(root/job/'audit.json')['slices']['coco_small']
    for col,k in enumerate(('match50','match75')):
        check(abs(hits[small,col].mean()*100.-before[k])<1.e-7,'wrong per-GT summary '+job)
    return hits.astype(bool)


def tally(a,b):
    if a.shape!=b.shape or a.dtype!=np.bool_ or b.dtype!=np.bool_ or a.ndim!=1:
        raise ValueError('expected aligned binary indicators')
    return dict(gt=len(a),before=int(a.sum()),after=int(b.sum()),gained=int((~a&b).sum()),
                lost=int((a&~b).sum()),net=int(b.sum())-int(a.sum()))


def registry(root,style):
    jobs = read(DEFAULT.parent/'edge_router.json')['jobs']
    final = {name:j['input'] for name,j in jobs.items()}
    if style:
        for k,j in read(DEFAULT.parent/'scene_style.json')['jobs'].items():
            check(j==jobs[k] and k.startswith('rt_'),'style and scene use different inputs')
            final['st_'+k[3:]+'_joint'] = j['input']
    return final


def comparisons(items):
    for key,ref in items.items():
        yield key,ref
        if key.startswith('st_'):
            yield key,'rt_'+key[3:-6]
        if key in ('rt_student','rt_dual','rt_focus'):
            for kind in ('uniform','role','project'):
                yield key,'rt_'+kind+'_'+key[3:]
        if key.startswith('rt_clip_'):
            yield key,'rt_'+key[8:]


def geometry_registry():
    docs = {'geometry':read(DEFAULT.parent/'annotation_geometry.json'),
            'ray':read(DEFAULT.parent/'ray_views.json')}
    mapping = read(DEFAULT.parent/'geometry_records.json')
    for job,spec in mapping['jobs'].items():
        cfg = docs[spec['study']]
        grid = cfg['panels'][spec['panel']]
        name = spec['name']
        check(name in grid['jobs'] and cfg['jobs'][name]['input']==spec['source']
              and spec['method'] in grid['methods'],'unverified geometry job '+job)
    return mapping


def run(root,style=False,complete=False,official=False,geometry=False):
    check(not (style and geometry),'use one study at a time')
    plan = geometry_registry() if geometry else None
    index = ({k:s['source'] for k,s in plan['jobs'].items()} if geometry else registry(root,style))
    derived = dict(index)
    valid = {k:v for k,v in index.items() if (root/k/'done.json').exists()}
    check(valid and (not complete or len(valid)==len(index)),'unfinished inputs')
    model = load(root/'edge_scene.json')
    novel = sorted(model['novel'])
    gt = annotation('novel')
    ids,_,groups = masks(gt)
    check(sorted(gt.getCatIds())==list(range(1,72)) and
          sorted({r['category_id'] for r in gt.anns.values()})==novel,'different category subset')
    lookup = sources('val')
    names = np.array([lookup[gt.anns[k]['image_id']] for k in ids])
    check(set(names)==set(DOMAINS),'missing dataset')
    small = groups['coco_small']
    values,rows = {},[]
    pairs = ([(a,b) for a,refs in plan['comparisons'].items() if a in valid for b in refs]
             if geometry else comparisons(valid))
    for candidate,ref in pairs:
        if ref in derived and ref not in valid:
            check(not complete,'missing comparison '+ref)
            continue
        if not (root/ref/'audit.json').exists():
            check(not complete,'missing parent '+ref)
            continue
        for k in (ref,candidate):
            if k not in values:
                values[k] = indicators(root,k,ids,small)
        for key in ('all','coco_small','u8','lt16','edge','erp','other'):
            sel = groups[key]
            for name in ('all',*DOMAINS):
                pick = sel if name=='all' else sel[names[sel]==name]
                if not len(pick):
                    continue
                for j,t in enumerate((.50,.75)):
                    counts = tally(values[ref][pick,j],values[candidate][pick,j])
                    rows.append(dict(candidate=candidate,reference=ref,group=key,source=name,
                                     iou=t,**counts))
    table(root/('ray_counts.csv' if geometry else 'router_counts.csv'),rows)
    print(len(rows),'source and size comparisons',len(valid),'models',flush=True)
    if not official:
        return
    with redirect_stdout(io.StringIO()):
        full = COCO(str(V2/'annotations/val_full.json'))
    full.dataset.setdefault('info',{})
    path = root/('ray_validation.csv' if geometry else 'router_official.csv')
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as stream:
            for r in csv.DictReader(stream):
                check(r['job'] not in cache,'duplicate official checks')
                cache[r['job']] = r
    for job,parent in valid.items():
        done = read(root/job/'done.json')
        info = read(root/job/'audit.json')
        raw = read(root/parent/'audit.json')
        check(done['reference_sha256']==raw['predictions_sha256'] and
              done['job']['source']==parent and info['scores']['Base_AP50']==raw['scores']['Base_AP50'],
              'invalid predecessor '+job)
        if geometry:
            spec = plan['jobs'][job]
            cfg = read(DEFAULT.parent/('ray_views.json' if spec['study']=='ray' else 'annotation_geometry.json'))
            inputs = cfg['jobs'][spec['name']]['origins']
            check(done['job']['profile']==spec['method'] and done['proof']['model']==cfg['model']
                  and done['proof']['inputs']==inputs and bool(done['external_teacher'])==('teacher' in inputs)
                  and done['proof']['source_sha256']=={k:read(root/v/'audit.json')['predictions_sha256']
                      for k,v in inputs.items()},'mismatched detector association '+job)
        candidate = predictions(root,job)
        if job in cache:
            rec = cache[job]
            check(rec['predictions_sha256']==info['predictions_sha256'] and
                  rec['parent_sha256']==raw['predictions_sha256'],'changed official predictions')
        else:
            source = predictions(root,parent)
            compare(source,candidate,set(novel))
            out = standard(full,candidate,novel)
            rec = dict(job=job,parent=parent,n=len(candidate),**out,
                       predictions_sha256=info['predictions_sha256'],parent_sha256=raw['predictions_sha256'])
            print(job,round(out['AP_s'],4),round(out['AP'],4),flush=True)
        check(all(abs(float(rec[k])-info['scores']['Novel_'+k])<1.e-7 for k in
                  ('AP','AP50','AP75','AP_s','AP50_s')),'COCO disagreement '+job)
        cache[job] = rec
        table(path,list(cache.values()))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--style',action='store_true')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--official',action='store_true')
    cli.add_argument('--geometry',action='store_true')
    run(**vars(cli.parse_args()))
