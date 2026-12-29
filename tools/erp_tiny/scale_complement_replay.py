"""Test the independent extra magnification from the very same student, never repeating the native vote."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .admission_replay import PROFILES, adjust, load_sector, native_key, specs, split_views, windows
    from .bag_geometry import DEFAULT, RAY, StudentGeometry, archive, by_image, check, digest, predictions, read, table
    from .horizon import high_resolution, layout
    from .horizon_replay import unpack
    from .scale_complement import CASES, PARAMS, combine
except ImportError:
    from admission_replay import PROFILES, adjust, load_sector, native_key, specs, split_views, windows
    from bag_geometry import DEFAULT, RAY, StudentGeometry, archive, by_image, check, digest, predictions, read, table
    from horizon import high_resolution, layout
    from horizon_replay import unpack
    from scale_complement import CASES, PARAMS, combine


EMPTY = np.empty((0,6),float)


def row(i,det):
    c,s,x,y,u,v = map(float,det)
    return dict(image_id=int(i),category_id=int(c),score=s,bbox=[x,y,u-x,v-y])


def extra_views(root,images,medium,zoom,categories):
    shapes = specs(images,PROFILES['combo_nested_band_joint'])
    name = medium['job']['id']
    angles = {str(i):[s.geometry for s in group] for i,group in shapes.items()}
    detailed = split_views(windows(root/name,medium,angles),shapes,categories)
    strip = {im['id']:layout(im['width'],im['height'],'combo_band45') for im in images}
    path = root/zoom['job']['id']/'windows.npz'
    check(len(detailed)==2 and sha256(path.read_bytes()).hexdigest()==zoom['windows_sha256'],
          'invalid unused view archive')
    with np.load(path,allow_pickle=False) as features:
        other = unpack(features['rows'],strip,categories)
    return (*detailed,other)


def complementary(levels,i,w,h):
    if len(levels)!=3:
        raise ValueError('need 2x, 3x and 4.5x views')
    if high_resolution(w,h):
        return np.concatenate([m.get(i,EMPTY) for m in levels[:2]]),2
    return levels[2].get(i,EMPTY),1


def inputs(root,spec,prior,geo):
    meta = {k:read(root/v/'done.json') for k,v in spec.items()}
    profiles = dict(budget='combo_nested_budget_band_joint',medium='combo_nested_band_joint',zoom='combo_band45')
    job = meta['budget']['job']
    native = native_key(job['source'])
    coarse = read(root/native/'done.json')
    check(coarse['job']['profile']=='native' and not meta['head'].get('extra_model') and
          not meta['head'].get('external_teacher') and meta['head']['job']['source']=='ad_'+job['id']+'_protected',
          'not a single calibrated student')
    for k,profile in profiles.items():
        j = meta[k]['job']
        check(j['profile']==profile and j['id']==spec[k] and j['action']=='infer' and
              all(j[a]==job[a] for a in ('seed','source','config')) and
              meta[k]['windows_sha256'] and meta[k]['predictions_sha256']==read(root/j['id']/'audit.json')['predictions_sha256'],
              'changed input or different view')
    check(all(v['input_sha256']==coarse['input_sha256'] for v in meta.values()) and
          coarse['job']['seed']==job['seed'] and set(prior.novel)==geo.novel,'changed checkpoint or vocabulary')
    rows = predictions(root,spec['head'])
    base = by_image(predictions(root,native))
    views = extra_views(root,geo.images,meta['medium'],meta['zoom'],list(range(1,72)))
    fresh,added = [],0
    for im in geo.images:
        i,w,h = im['id'],im['width'],im['height']
        raw,n = complementary(views,i,w,h)
        added += n
        novel = raw[np.isin(raw[:,0],prior.novel)]
        if len(novel):
            adjusted = adjust(prior,novel,base.get(i,EMPTY),w,h,zero_based=False)
            fresh.extend(row(i,det) for det in adjusted)
    check(added==1510 and len(geo.images)==1228,'different view distribution')
    revised = dict(geo.refine(fresh,('bands',)))['bands']
    proof = dict(images=geo.signature,window_hashes={k:meta[k]['windows_sha256'] for k in profiles},
                 inputs=spec,checkpoint=coarse['input_sha256'],native=coarse['predictions_sha256'],
                 parent=meta['head']['predictions_sha256'],fresh=digest(revised),new_views=added)
    return rows,by_image(revised),proof


def process(rows,unused,geo,mode):
    slots = defaultdict(list)
    for j,r in enumerate(rows):
        if r['category_id'] in geo.novel:
            slots[r['image_id']].append(j)
    source = by_image([r for r in rows if r['category_id'] in geo.novel])
    out,total = list(rows),Counter()
    for i,ix in slots.items():
        w,h = geo.wh[geo.order[i]]
        old = source[i]
        extra = unused.get(i,EMPTY)
        merged,values = combine(old,extra,w,h,mode,i)
        total.update(values)
        check(len(merged)==len(ix) and np.isin(merged[:,0],list(geo.novel)).all(),'changed output budget')
        for index,a,b in zip(ix,old,merged):
            if not np.array_equal(a,b):
                out[index] = row(i,b)
                if np.array_equal(a[2:],b[2:]):
                    out[index]['bbox'] = rows[index]['bbox']
    return out,dict(total)


def run(root,recipe,panel,only=None,complete=False):
    cfg = read(recipe)
    spec = cfg['panels'][panel]
    jobs,cases = spec['jobs'],spec['cases']
    check(set(cases)<=set(CASES) and cfg['model']==RAY and (not only or set(only)<=set(jobs))
          and not(only and complete),'invalid study')
    geo = StudentGeometry(root)
    prior,sector = load_sector(root/'sector_prior.json','sector',cfg['sector'])
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('scale_complement','scale_complement_replay','bag_geometry','geometry_replay',
                             'horizon','fusion','student_prior','nested_replay','horizon_replay')})
    path = root/('scale_complement_'+panel+'.csv')
    saved = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                tag = r['base'],r['case']
                check(r['code']==code and tag not in saved and tag[0] in jobs and tag[1] in cases,
                      'different study')
                saved[tag] = r
    for base in only or jobs:
        names = cfg['jobs'][base]
        head = names['head']
        rows,extra,proof = inputs(root,names,prior,geo)
        proof.update(code=code,params=PARAMS,sector=sector,model=RAY)
        ref = read(root/head/'audit.json')
        for mode in cases:
            idx = base,mode
            key = head if mode=='identity' else 'sc_'+base+'_'+mode
            if idx in saved:
                r = saved[idx]
                check(r['input']==digest(proof) and r['job']==key
                      and read(root/key/'audit.json')['predictions_sha256']==r['output']
                      and sha256((root/key/'predictions.bbox.json').read_bytes()).hexdigest()==r['output'],
                      'invalid cache')
                continue
            changed,counts = process(rows,extra,geo,mode)
            if mode=='identity':
                check(changed==rows,'identity should be exact')
                info = ref
            else:
                info = archive(root,key,head,mode,'同一学生补足尺度 '+mode,changed,dict(proof,counts=counts))
            val,slices = info['scores'],info['slices']
            check(val['Base_AP50']==ref['scores']['Base_AP50'] and info['boxes']==ref['boxes'],
                  'changed base score or detection count')
            hits = {k:round(slices[g]['gt']*slices[g][point]/100.) for k,g,point in
                   [('small_hits','coco_small','match50'),('small_hits75','coco_small','match75'),
                    ('u8_hits','u8','match50')]}
            record = dict(base=base,case=mode,job=key,forwards=3402 if mode=='identity' else 4912,
                          **counts,**{k:val[k] for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP50',
                                                       'Novel_AP','Novel_AP75','Base_AP50')},
                          **hits,input=digest(proof),output=info['predictions_sha256'],code=code)
            saved[idx] = record
            table(path,[saved[a,b] for a in jobs for b in cases if (a,b) in saved])
            print(key,*(round(record[k],3) for k in ('Novel_AP_s','Novel_AP','u8_hits','small_hits')),flush=True)
    check(saved and (not complete or len(saved)==len(jobs)*len(cases)),'missing scale comparisons')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'scale_complement.json')
    cli.add_argument('--panel',default='main',choices=['main','seeds'])
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
