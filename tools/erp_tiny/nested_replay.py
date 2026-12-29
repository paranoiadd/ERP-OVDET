"""Screen cached scale combinations on CPU, then verify each live result independently."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .prepare import native_key
    from .audit import V2, annotation, check, evaluate, read, table, validate_rows
    from .box_vote import load_models
    from .fusion import load_source
    from .horizon_replay import unpack
    from .joint_replay import exported
    from .nested import PROFILES, full, fuse
    from .operating import points, population
    from .quality import load_table
    from .support import classes
except ImportError:
    from prepare import native_key
    from audit import V2, annotation, check, evaluate, read, table, validate_rows
    from box_vote import load_models
    from fusion import load_source
    from horizon_replay import unpack
    from joint_replay import exported
    from nested import PROFILES, full, fuse
    from operating import points, population
    from quality import load_table
    from support import classes

# Only observed inputs. No artificial resizing of a saved prediction.
INPUTS = {'focus': ('f_dense_focus_check', 'g_s20', 'g_s30'),
          'dense': ('f_dense_check', 'h_s20', 'h_s30'),
          'base': ('n90', 's20', 's30')}


def digest(rows):
    return sha256(json.dumps(rows, allow_nan=False, separators=(',',':')).encode()).hexdigest()


def specs(images, policy):
    return {im['id']: policy.specs(im['width'], im['height']) for im in images}


def read_views(folder, meta, shapes, categories):
    path = folder/'windows.npz'
    sizes = {i:len(v) for i,v in shapes.items()}
    check(set(sizes.values()).issubset({1,2}) and meta['windows'] == sum(sizes.values()) and
          sha256(path.read_bytes()).hexdigest() == meta['windows_sha256'], 'incomplete nested views')
    with np.load(path,allow_pickle=False) as archive:
        packed = archive['rows']
    return split_views(packed,shapes,categories)


def split_views(packed,shapes,categories):
    sizes = {i:len(v) for i,v in shapes.items()}
    count = max(sizes.values())
    check(packed.ndim == 2 and packed.shape[1] == 8 and np.isin(packed[:,1],range(count)).all(),
          'invalid detail index')
    # Right-align the final strip. A two-pass image has no observation in the middle slot.
    arrays = []
    slot = packed[:,1]+np.fromiter((count-sizes.get(i,0) for i in packed[:,0]),dtype=int)
    check(np.isin(slot,range(count)).all(), 'extra detail index or unknown image')
    for j in range(count):
        part = packed[slot==j].copy()
        part[:,1] = 0
        windows = {i:v[j-count] for i,v in shapes.items() if len(v)>=count-j}
        arrays.append(unpack(part,windows,categories))
    return arrays


def read_scale(base, key, scale, images, checkpoint):
    meta = read(base/key/'done.json')
    check(meta['job']['id']==key and meta['job']['profile']==scale and meta['job']['action']=='infer'
          and meta['input_sha256']==checkpoint, 'wrong scale or weights '+key)
    return load_source(base,key,images)


def combine(base, policy, arrays, images):
    # The same learned tables and unmodified image dimensions are used at inference.
    models, box_sha = load_models(base/'box_models.json') if policy.boxes else ({}, '')
    quality, quality_sha = load_table(base/'quality.json') if policy.scores else ({}, '')
    empty = np.empty((0,6))
    predictions = []
    pixels = 0
    forwards = 0
    reference = 0
    original = 0
    for im in images:
        i, w, h = im['id'], im['width'], im['height']
        observed = arrays if policy.has_middle(w,h) else (arrays[0],arrays[-1])
        raw = [a.get(i,empty) for a in observed]
        forwards += len(raw)
        det = fuse(policy, raw, w, h, models.get('flat'), quality.get('repeat'))
        predictions.extend(exported(i, det))
        pixels += sum(s.padded_pixels for s in policy.specs(w,h))
        reference += full(w,h,'triple').padded_pixels
        original += full(w,h,'native').padded_pixels
    return predictions, dict(forwards=forwards,detail_pixels=pixels,
                             detail_vs_3x=pixels/reference,total_vs_native_3x=(pixels+original)/(reference+original),
                             box_sha256=box_sha,calibration_sha256=quality_sha,boxes=len(predictions),
                             rows_sha256=digest(predictions))


def score(rows):
    gt = annotation('novel')
    validate_rows(gt,rows)
    metrics, per_class, ev = evaluate(gt,rows)
    p = points(*population(gt,ev),np.ones((1,len(gt.imgs)),int),budgets=(.1,.5))
    del ev
    _, meta, _ = classes(gt)
    common = [name for name, info in meta.items() if info['supported']]
    check(len(common)==10,'different common classes')
    other,_,_ = evaluate(annotation('base'),rows)
    return dict(AP_s=metrics['AP_s'], AP50_s=metrics['AP50_s'],
                common_AP_s=float(np.mean([per_class[k]['AP_s'] for k in common])),
                common_AP50_s=float(np.mean([per_class[k]['AP50_s'] for k in common])),
                Novel_AP50=metrics['AP50'], Novel_AP=metrics['AP'], Base_AP50=other['AP50'],
                tp122=p['tp'][0,0],fp122=p['fp'][0,0],tp614=p['tp'][0,1],fp614=p['fp'][0,1])


def pack_full(rows, images, scale):
    """Repeat Strip.restore for cached full-frame detections at the detail scales."""
    packed, clipped = {},0
    for im in images:
        i = im['id']
        if i not in rows:
            continue
        source = rows[i]
        frame = full(im['width'],im['height'],scale)
        out = frame.restore(source)
        check(len(out)==len(source) and np.array_equal(out[:,:2],source[:,:2]),
              'full-frame packing removed a box or changed the class')
        # Permit only clipping of coordinates infinitesimally outside the frame.
        upper = np.array([im['width'],im['height']]*2)
        check(np.array_equal(out[:,2:],np.clip(source[:,2:],0.,upper)) and
              np.max(abs(out[:,2:]-source[:,2:]),initial=0.)<.002,
              'full-view change beyond boundary clipping')
        clipped += int(np.count_nonzero((out[:,2:]!=source[:,2:]).any(1)))
        packed[i] = out
    check(set(packed)==set(rows),'unknown view image')
    return packed,clipped


def screen(base, bundle, images, categories, unclipped=False):
    native, middle, high = INPUTS[bundle]
    checkpoint = read(base/native/'done.json')['input_sha256']
    a, sha_a = read_scale(base,native,'native',images,checkpoint)
    b, sha_b = read_scale(base,middle,'double',images,checkpoint)
    c, sha_c = read_scale(base,high,'triple',images,checkpoint)
    hits_b = hits_c = 0
    if not unclipped:
        b,hits_b = pack_full(b,images,'double')
        c,hits_c = pack_full(c,images,'triple')
    views = {'full':(c,sha_c)}
    for name in ('band','thin'):
        folder = base/('z_'+bundle+'_'+name+'30')
        meta = read(folder/'done.json')
        check(meta['input_sha256']==checkpoint and meta['job']['profile']=='combo_'+name+'30'
              and meta['job']['action']=='infer', 'unmatched detail student')
        shape = specs(images, PROFILES['combo_nested_'+name+'_pair'])
        check(read(folder/'timing.json')['choices']=={str(k):v[0].geometry for k,v in shape.items()},
              'different high-resolution strip')
        d, = read_views(folder, meta, shape, categories)
        views[name] = (d, meta['windows_sha256'])
    files = ('nested.py','nested_replay.py','box_policy.py','box_vote.py','consensus.py',
             'quality.py','fusion.py','geometry.py','horizon.py','horizon_replay.py',
             'joint_replay.py','size_policy.py','stability.py','audit.py','operating.py','support.py')
    code = {f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in files}
    version = digest(code)
    out = []
    for key, policy in PROFILES.items():
        if policy.shape not in views or getattr(policy,'prior',''):
            # Source-resolution routing uses another observation and is checked separately.
            continue
        last, sha = views[policy.shape]
        det, attrs = combine(base,policy,[a,b,last] if policy.middle else [a,last],images)
        row = dict(bundle=bundle,profile=key,**score(det),**attrs,input_sha256=checkpoint,code_sha256=version,
                   native_sha256=sha_a,double_sha256=sha_b if policy.middle else '',fine_sha256=sha,
                   clipped_double=hits_b if policy.middle else 0,clipped_triple=hits_c if policy.shape=='full' else 0)
        out.append(row)
        print(key, *(round(row[k],3) for k in ('AP_s','AP50_s','common_AP_s','Novel_AP50','Base_AP50')),
              row['tp122'], row['tp614'], flush=True)
    path = base/(('nested_screen_' if unclipped else 'nested_aligned_')+bundle+'.csv')
    if path.exists():
        import csv
        with path.open(encoding='utf-8-sig') as stream:
            previous = list(csv.DictReader(stream))
        check(len(previous)==len(out) and all(p['profile']==r['profile'] and
              p['rows_sha256']==r['rows_sha256'] and p['input_sha256']==r['input_sha256']
              for p,r in zip(previous,out)), 'previous nested screen has different predictions')
    table(path,out)


def verify(base, images, categories, complete):
    import csv
    results, missing, cache = [], [], {}
    for bundle in INPUTS:
        path = base/('nested_aligned_'+bundle+'.csv')
        check(not complete or path.is_file(), 'missing aligned independent screen '+bundle)
        if path.is_file():
            with path.open(encoding='utf-8-sig') as stream:
                for row in csv.DictReader(stream):
                    key = (row['input_sha256'],row['profile'])
                    check(key not in cache,'ambiguous screen')
                    cache[key] = row
    for job in read(base/'plan.json')['queue']:
        if job['profile'] not in PROFILES:
            continue
        folder = base/job['id']
        if not (folder/'audit.json').is_file():
            missing.append(job['id'])
            continue
        meta = read(folder/'done.json')
        check(meta['job']==job,'changed inference settings')
        policy = PROFILES[job['profile']]
        source = native_key(job['source'])
        a, sha = read_scale(base,source,'native',images,meta['input_sha256'])
        shape = specs(images,policy)
        check(read(folder/'timing.json')['choices']=={str(k):[s.geometry for s in v] for k,v in shape.items()},
              'different detail windows')
        details = read_views(folder,meta,shape,categories)
        det, attrs = combine(base,policy,[a,*details],images)
        for name in ('box_sha256','calibration_sha256'):
            check(attrs[name]==meta.get(name,''),'unexpected table hash')
        raw = (folder/'predictions.bbox.json').read_bytes()
        check(sha256(raw).hexdigest()==meta['predictions_sha256'] and det==json.loads(raw),
              'live fusion differs from separate native and saved details')
        prior = cache.get((meta['input_sha256'],job['profile']))
        if prior:
            check(attrs['rows_sha256']==prior['rows_sha256'], 'independent CPU screen disagrees with live boxes')
            scores = read(folder/'audit.json')['scores']
            for name in ('AP_s','AP50_s','Novel_AP50','Novel_AP','Base_AP50'):
                audit_name = 'Novel_'+name if name.startswith('AP') else name
                check(abs(float(prior[name])-scores[audit_name])<1.e-7,'screen metric mismatch')
        results.append(dict(job=job['id'],profile=job['profile'],screen_checked=int(bool(prior)),
                            **attrs,native_sha256=sha,detail_sha256=meta['windows_sha256'],
                            input_sha256=meta['input_sha256'],predictions_sha256=meta['predictions_sha256']))
        print(job['id'],len(det),'matched',bool(prior),flush=True)
    check(results and (not complete or not missing),'missing live observations')
    table(base/'nested_replay.csv',results)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument('--screen',choices=tuple(INPUTS))
    modes.add_argument('--complete',action='store_true')
    cli.add_argument('--unclipped',action='store_true',help='reproduce the pre-alignment screen only')
    args = cli.parse_args()
    if args.unclipped and not args.screen:
        cli.error('--unclipped requires --screen')
    records = read(V2/'annotations/val_full.json')
    images = records['images']
    categories = [c['id'] for c in records['categories']]
    if args.screen:
        screen(args.base,args.screen,images,categories,args.unclipped)
    else:
        verify(args.base,images,categories,args.complete)
