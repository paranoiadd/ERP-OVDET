"""Isolate the effect of choosing fine-view resolution using image dimensions only."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

try:
    from .audit import V2, annotation, check, masks, read, table
    from .horizon import ROUTES, high_resolution, layout
    from .nested import PROFILES as NESTED
    from .nested_replay import digest, score
    from .route_test import original, matched
except ImportError:
    from audit import V2, annotation, check, masks, read, table
    from horizon import ROUTES, high_resolution, layout
    from nested import PROFILES as NESTED
    from nested_replay import digest, score
    from route_test import original, matched

# The two direct calibration variants apply the original coordinate model only within its scale range.
# The strip path uses zoom * (1333 / w), whereas mmcv uses (zoom * 1333) / w.
# At a half-pixel boundary the two are not interchangeable.
CONTROLS = {k:v
            for k,v in ROUTES.items() if not k.startswith('combo_blur_')}
CONTROLS.update(combo_nested_resfull_pair=('combo_full30','combo_band45'),
                combo_nested_resthin_pair=('combo_nested_thin_pair','combo_band45'))
VARIABLE = {key:(key.replace('budget_',''),'combo_band45') for key in NESTED
            if key.startswith('combo_nested_budget_')}
CONTROLS.update(VARIABLE)
SHAPES = dict(combo_nested_resfull_pair='combo_source_full',
              combo_nested_resthin_pair='combo_source_budget')


def group_by_profile(plan, base):
    runs = defaultdict(dict)
    for item in plan:
        if item['action']!='infer' or not (base/item['id']/'audit.json').is_file():
            continue
        src, profile = item['source'], item['profile']
        if profile not in CONTROLS and not any(profile in options for options in CONTROLS.values()) and \
                not profile.startswith('combo_blur_'):
            continue
        check(profile not in runs[src] and read(base/item['id']/'done.json')['job']==item,
              'duplicate or unverified measurement')
        runs[src][profile] = item['id']
    return runs


def selection(gt):
    images = gt.imgs
    chosen = {i:high_resolution(im['width'],im['height']) for i,im in images.items()}
    path = V2.parent/'v1/manifests/image_id_map.jsonl'
    body = path.read_bytes()
    check(sha256(body).hexdigest()==read(V2/'manifests/split_rules.json')['parent_checksums_sha256']
          ['manifests/image_id_map.jsonl'], 'different sources')
    scenes = {r['image_id']:(r['source'],r['group_id']) for r in map(json.loads,body.splitlines())
              if r['exported'] and r['split']=='val'}
    high = {scenes[i] for i,flag in chosen.items() if flag}
    check(set(chosen)==set(scenes) and len(high)==2 and sum(chosen.values())==282,'changed image split')
    return chosen, scenes


def combine(low, high, chosen):
    # Sorting by image ID preserves each detector's tie order within each image.
    rows = [r for branch,records in enumerate((low,high)) for r in records
            if chosen[r['image_id']]==bool(branch)]
    return sorted(rows,key=lambda r:r['image_id'])


def budgets(gt, profile):
    spec = SHAPES.get(profile,profile)
    total, baseline, forwards = 0,0,0
    for im in gt.imgs.values():
        w,h = im['width'],im['height']
        parts = NESTED[profile].specs(w,h) if profile in VARIABLE else (layout(w,h,spec),)
        total += sum(p.padded_pixels for p in parts)
        forwards += 1+len(parts)
        baseline += layout(w,h,'combo_full30').padded_pixels
    return total, total/baseline, forwards


def detector_rows(rows):
    """Match MMDetection's key order for the JSON digest. Keep detections in input order."""
    fields = ('image_id','bbox','score','category_id')
    expected = set(fields)
    check(all(set(row)==expected for row in rows),'unexpected detector record')
    return [{k:row[k] for k in fields} for row in rows]


def corrected_full(base,gt,source,key,meta):
    """Apply the frozen coordinate head to the independently recorded full-height strip."""
    try:
        from .box_policy import adjust
        from .box_vote import load_models
        from .fusion import merge
        from .joint_replay import exported
        from .nested_replay import read_scale, read_views
        from .prepare import native_key
    except ImportError:
        from box_policy import adjust
        from box_vote import load_models
        from fusion import merge
        from joint_replay import exported
        from nested_replay import read_scale, read_views
        from prepare import native_key
    images = list(gt.imgs.values())
    coarse,_ = read_scale(base,native_key(source),'native',images,meta['input_sha256'])
    shapes = {k:(layout(im['width'],im['height'],'combo_full30'),) for k,im in gt.imgs.items()}
    check(meta['job']['profile']=='combo_full30' and meta['job']['source']==source and
          read(base/key/'timing.json')['choices']=={str(i):v[0].geometry for i,v in shapes.items()},
          'incorrect full-height strip reference')
    detail, = read_views(base/key,meta,shapes,list(gt.cats))
    models, box_sha = load_models(base/'box_models.json')
    out = []
    empty = np.empty((0,6))
    for im in images:
        i,w,h = im['id'],im['width'],im['height']
        pair = [coarse.get(i,empty),detail.get(i,empty)]
        det = merge(*pair,w,h,'support')
        det = adjust(det,pair,('native','triple'),w,h,models['flat'])
        out.extend(exported(i,det))
    return detector_rows(out),box_sha


def replay(base, gt, runs, chosen, screen, budget=False):
    for source, bundle in runs.items():
        for profile, (a,b) in CONTROLS.items():
            if budget and profile not in VARIABLE:
                continue
            if screen and not budget and source!='f_dense_focus':
                continue
            if a not in bundle or b not in bundle or (not screen and profile not in bundle):
                continue
            left, low, _ = original(base,bundle[a])
            right, high, _ = original(base,bundle[b])
            check(left['input_sha256']==right['input_sha256'],'mixed source weights')
            box_sha = ''
            if profile=='combo_nested_resfull_pair':
                low,box_sha = corrected_full(base,gt,source,bundle[a],left)
            rows = combine(low,high,chosen)
            predictions_sha = digest(rows)
            name = bundle.get(profile,'')
            if screen:
                metrics = score(rows)
            else:
                meta, observed, report = original(base,name)
                check(meta['input_sha256']==left['input_sha256'],'incorrect deployed weights')
                if box_sha:
                    check(meta['box_sha256']==box_sha,'different full-view calibration')
                matched(low,high,observed,chosen)
                check(predictions_sha==digest(sorted(observed,key=lambda r:r['image_id'])),'different prediction order')
                metrics = {k:report['scores'][k] for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP50','Novel_AP','Base_AP50')}
            pixels, ratio, forwards = budgets(gt,profile)
            print(profile,source,bundle[a],bundle[b],round(ratio,3),round(metrics['Novel_AP50'],3),flush=True)
            yield dict(job=name,profile=profile,source=source,low=bundle[a],high=bundle[b],high_images=282,
                       high_scenes=2,detail_pixels=pixels,detail_vs_3x=ratio,forwards=forwards,**metrics,
                       rows_sha256=predictions_sha,input_sha256=left['input_sha256'],
                       low_sha256=left['predictions_sha256'],high_sha256=right['predictions_sha256'],
                       low_box_calibration=box_sha,low_after_calibration=digest(low) if box_sha else '')


def split_rows(gt, ids, small, hits, records, members):
    """Keep unlabeled sequences and restrict counts to the 18 actual novel categories."""
    classes = sorted({a['category_id'] for a in gt.anns.values() if not a.get('iscrowd')})
    complete = [gt.anns[k] for k in ids if gt.anns[k]['image_id'] in members]
    counts = Counter(a['category_id'] for a in complete)
    target = [i for i in small if gt.anns[ids[i]]['image_id'] in members]
    small_count = Counter(gt.anns[ids[i]]['category_id'] for i in target)
    true = Counter(gt.anns[ids[i]]['category_id'] for i in target if hits[i])
    # Category lists in val_novel.json still include the Base names.
    detected = Counter(r['category_id'] for r in records if r['image_id'] in members and r['score']>=.5)
    labeled = len({a['image_id'] for a in complete})
    for cat in classes:
        yield dict(images=len(members),novel_labeled_images=labeled,category=gt.cats[cat]['name'],
                   gt=counts[cat],small_gt=small_count[cat],small_hits=true[cat],
                   detections_all_sizes_score_ge_half=detected[cat])


def source_effects(base, gt, runs, chosen, scenes, details=None):
    ids,image,sizes = masks(gt)
    ids_by_image = sorted(gt.imgs)
    high = np.array([chosen[k] for k in ids_by_image])
    groups = {'all_high':high, 'others':~high}
    for key in sorted({scenes[k] for k,flag in chosen.items() if flag}):
        members = np.array([scenes[k]==key for k in ids_by_image])
        check(np.all(high[members]), 'split sources are mixed')
        groups['high_'+str(members.sum())] = members
    check(len(groups)==4,'unexpected resolution groups')
    profiles = ['combo_band30','combo_band45','combo_blur_control','combo_blur_band']
    for source,bundle in runs.items():
        if not all(p in bundle for p in profiles):
            continue
        names = [bundle[p] for p in profiles]
        data = [original(base,n) for n in names]
        check(len({m['input_sha256'] for m,_,_ in data})==1,'intervention changed weights')
        # Only the high resolution group can change. No lower resolution image is resampled.
        for _, observed,_ in data[2:]:
            matched(data[0][1],observed,observed,chosen)
        hits = []
        for n in names:
            with np.load(base/n/'per_gt.npz',allow_pickle=False) as z:
                check(np.array_equal(z['ids'],ids),'changed annotation order')
                hits.append(z['matches'][:,0].astype(int))
        hits = np.stack(hits)
        for group,mask in groups.items():
            if group.startswith('high_') and details is not None:
                active = {k for k,flag in zip(ids_by_image,mask) if flag}
                for name,hit,(_,records,_) in zip(names,hits,data):
                    for row in split_rows(gt,ids,sizes['coco_small'],hit,records,active):
                        details.append(dict(source=source,job=name,group=group,**row))
            for size in ('coco_small','lt16','u8'):
                ix = sizes[size]
                ix = ix[mask[image[ix]]]
                low,high_zoom,down_low,down_high = hits[:,ix].sum(1)
                if group=='others':
                    check(np.all(hits[0,ix]==hits[2,ix]) and np.all(hits[0,ix]==hits[3,ix]),
                          'unexpected difference on other images')
                    # Here high_zoom is the fixed 4.5x pass. The two interventions both use 3x outside the high group.
                yield dict(source=source,group=group,images=int(mask.sum()),size=size,gt=len(ix),
                           zoom3=low,zoom45=high_zoom,reduced3=down_low,reduced45=down_high,
                           gain=high_zoom-low,reduced_gain=down_high-down_low if group!='others' else '',
                           interaction=high_zoom-low-down_high+down_low if group!='others' else '')


def run(base,screen,complete,budget=False):
    plan = read(base/'plan.json')['queue']
    gt = annotation('novel')
    chosen,scenes = selection(gt)
    runs = group_by_profile(plan,base)
    rows = list(replay(base,gt,runs,chosen,screen or budget,budget))
    check(rows,'no complete input pair')
    if complete:
        expected = [j['id'] for j in plan if j['profile'] in CONTROLS]
        check(sorted(r['job'] for r in rows)==sorted(expected),'missing source resolution checks')
    if screen or budget:
        table(base/('budget_screen.csv' if budget else 'source_screen.csv'),rows)
        return
    table(base/'source_view_replay.csv',rows)
    details = []
    effects = list(source_effects(base,gt,runs,chosen,scenes,details))
    if effects:
        table(base/'source_view_effects.csv',effects)
        table(base/'source_view_classes.csv',details)
    if complete:
        arms = {j['source'] for j in plan if j['profile'].startswith('combo_blur_')}
        check(arms=={r['source'] for r in effects},'missing degradation controls')


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--screen',action='store_true')
    mode.add_argument('--complete',action='store_true')
    mode.add_argument('--budget',action='store_true',help='reassemble all available mixed view-count controls')
    run(**vars(cli.parse_args()))
