"""Test whole-image vs strip allocation at fixed branch counts on cached detections.

This is a validation diagnostic. Randomly assigning frames is not a test on new
scenes. Padding differs slightly when the same view is assigned to a different
aspect ratio, so measure real padded area separately from forward counts.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

try:
    from .audit import annotation, check, masks, read, table
    from .horizon import layout
    from .nested import PROFILES
    from .paired import calculate
    from .route_test import matched, original, randomize, virtual_dataset, weights
    from .source_view_replay import CONTROLS, budgets, group_by_profile, selection
    from .support import classes
except ImportError:
    from audit import annotation, check, masks, read, table
    from horizon import layout
    from nested import PROFILES
    from paired import calculate
    from route_test import matched, original, randomize, virtual_dataset, weights
    from source_view_replay import CONTROLS, budgets, group_by_profile, selection
    from support import classes


PRIMARY = 'combo_nested_budget_band_joint'
POLICIES = (PRIMARY, 'combo_nested_resthin_pair', 'combo_source_band', 'combo_source_budget')
SOURCES = ('f_dense_focus','last','f_dense','f_focus','r_frames')


def alternatives(active, groups, draws, seed=3407):
    """Rows 0, 1, 2 are the low branch, high branch, and dimension rule."""
    if draws < 1 or len(groups)!=len(active) or active.dtype!=np.bool_ or active.ndim!=1:
        raise ValueError('expected aligned assignment and scene ids')
    high = {groups[k] for k in np.flatnonzero(active)}
    chosen = [np.array([group==target for group in groups]) for target in high]
    chosen.sort(key=lambda a:-a.sum())
    if len(chosen)!=2 or not np.array_equal(chosen[0]|chosen[1],active):
        raise ValueError('expected two complete high-resolution scenes')
    flags = np.zeros((5+2*draws,len(groups)),bool)
    flags[1] = True
    flags[2:5] = [active,*chosen]
    slices = dict(global_frames=slice(5,5+draws),within_source=slice(5+draws,None))
    for i,(name,indices) in enumerate(slices.items()):
        strata = [g[0] if name=='within_source' else 0 for g in groups]
        flags[indices] = randomize(active,np.ones_like(active),strata,draws,seed+i)
    return flags, slices


def mix(flags, low, high):
    """Sum the per-image quantities for each complete assignment."""
    low, high = np.asarray(low), np.asarray(high)
    if low.shape!=high.shape or low.shape!=(flags.shape[1],) or flags.dtype!=np.bool_:
        raise ValueError('unaligned image measurements')
    return low.sum()+flags @ (high-low)


def cost(ims, pair, flags):
    values = []
    for policy in pair:
        branches = []
        for im in ims:
            w, h = im['width'], im['height']
            parts = PROFILES[policy].specs(w,h) if policy in PROFILES else (layout(w,h,policy),)
            branches.append([sum(p.padded_pixels for p in parts),1+len(parts)])
        values.append(np.asarray(branches,dtype=np.int64))
    return {name:mix(flags,values[0][:,i],values[1][:,i])
            for i,name in enumerate(('detail_pixels','forwards'))}


def summarize(values, subset):
    null = values[subset]
    lo,hi = np.percentile(null,[2.5,97.5])
    return dict(low_branch=float(values[0]), high_branch=float(values[1]),
                actual=float(values[2]), only_159=float(values[3]), only_123=float(values[4]),
                random_mean=float(null.mean()),random_low=float(lo),random_high=float(hi),
                excess=float(values[2]-null.mean()),
                fraction_at_least=float((null>=values[2]-1e-9).mean()),draws=len(null))


def assess(base,gt,bundle,source,profile,chosen,flags,sections):
    names = [bundle[v] for v in CONTROLS[profile]]
    live = bundle.get(profile,'')
    if live:
        names.append(live)
    records = [original(base,name) for name in names]
    check(len({m['input_sha256'] for m,_,_ in records})==1,'different upstream checkpoints')
    if live:
        matched(*(d for _,d,_ in records),chosen)
    ids = sorted(gt.imgs)
    stats = cost([gt.imgs[k] for k in ids],CONTROLS[profile],flags)
    pixels,_,passes = budgets(gt,profile)
    check(stats['detail_pixels'][2]==pixels and stats['forwards'][2]==passes,'live costs')
    check(np.all(stats['forwards'][5:]==passes),'changed forward budget')
    alt, rows = virtual_dataset(gt,records[0][1],records[1][1])
    outcomes = calculate(alt,rows,weights(flags))
    for name, values in outcomes.items():
        stats[name] = values[:,1:].mean(0)
        for i,(_,_,reference) in enumerate(records):
            check(abs(stats[name][i]-reference['scores']['Novel_'+name])<1.e-6,'AP recombination')
    _, meta, _ = classes(gt)
    common = np.array([bool(r['supported']) for r in meta.values() if r['small_gt']])
    stats['common_AP_s'] = outcomes['AP_s'][common,1:].mean(0)
    gt_ids, image, parts = masks(gt)
    counts = []
    for key in names[:2]:
        with np.load(base/key/'per_gt.npz',allow_pickle=False) as z:
            check(np.array_equal(z['ids'],gt_ids),'GT order')
            hit = z['matches'][:,0].astype(int)
        counts.append({k:np.bincount(image[parts[k]],weights=hit[parts[k]],minlength=len(ids))
                       for k in ('u8','lt16','coco_small')})
    for size in counts[0]:
        n = mix(flags, counts[0][size],counts[1][size])
        for i,(_,_,reference) in enumerate(records):
            check(abs(n[i]*100./len(parts[size])-reference['slices'][size]['match50'])<1.e-6,
                  'hit recombination')
        stats[size+'_hits'] = n
    print(source,profile,'live',live or 'pending',round(stats['AP_s'][2],4),
          round(stats['common_AP_s'][2],4),int(stats['coco_small_hits'][2]),flush=True)
    for scheme,indices in sections.items():
        for metric,values in stats.items():
            yield dict(source=source,profile=profile,low=names[0],high=names[1],live=live,
                       scheme=scheme,metric=metric,selected=int(flags[2].sum()),
                       **summarize(values,indices),input_sha256=records[0][0]['input_sha256'])


def run(base,complete=False):
    gt = annotation('novel')
    chosen, scenes = selection(gt)
    ids = sorted(gt.imgs)
    flags, sections = alternatives(np.array([chosen[i] for i in ids]),[scenes[i] for i in ids],2000)
    check(list(flags[3:5].sum(1))==[159,123],'unexpected sequence lengths')
    runs = group_by_profile(read(base/'plan.json')['queue'],base)
    rows = []
    # Track full 90k endpoints, the frame-recovery extension and single-factor controls.
    for source in SOURCES:
        bundle = runs[source]
        profiles = POLICIES if source=='f_dense_focus' else POLICIES[:2]
        for p in profiles:
            if not complete and not all(k in bundle for k in CONTROLS[p]):
                continue
            check(not complete or p in bundle,'missing live '+source+' '+p)
            rows.extend(assess(base,gt,bundle,source,p,chosen,flags,sections))
    check(rows,'no observed branch pairs')
    table(base/'budget_trial.csv',rows)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
