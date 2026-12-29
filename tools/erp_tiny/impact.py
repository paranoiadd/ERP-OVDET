"""Compare the same unseen instances. Keep the origin of a miss separate from its cause."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import numpy as np

try:
    from .audit import annotation, check, masks, read, table
    from .paired import resample
except ImportError:
    from audit import annotation, check, masks, read, table
    from paired import resample


def changes(x, y, covered, proposals):
    gained = ~x & y
    lost = x & ~y
    # Prioritize a final detection, including cases where regression improved a proposal.
    out = dict(kept=x & y, gained=gained, lost=lost, neither=~x & ~y,
               gained_no_proposal=gained & ~covered & ~proposals,
               gained_proposal_only=gained & ~covered & proposals,
               gained_final_unmatched=gained & covered,
               missed_no_proposal=~x & ~covered & ~proposals,
               missed_proposal_only=~x & ~covered & proposals,
               missed_final_unmatched=~x & covered)
    return out


def training_index(jobs, paths):
    # The same 4k schedule occurs under several initial checkpoints.
    result = {}
    for j in jobs:
        if j['action']=='train' and j['id'] in paths:
            key = (j['source'],j['config'],j['steps'],j['seed'])
            check(key not in result, 'ambiguous training comparison '+j['id'])
            result[key] = j['id']
    return result


def compare(root):
    gt = annotation('novel')
    ids, img, groups = masks(gt)
    tests, weights = resample(gt,2000,'scene')
    n = len(gt.imgs)
    # Columns are the same resampled validation scenes for every comparison.
    weights = weights.astype(np.float64)
    order = ('all','coco_small','lt16','u8','8to16','16to32','ge32','lt32_edge','lt32_outside')
    group_counts = np.stack([np.bincount(img[groups[g]],minlength=n) for g in order],axis=1)
    totals = weights @ group_counts
    paths = {p.parent.name for p in root.glob('*/per_gt.npz')}

    @lru_cache(None)
    def load(key):
        with np.load(root/key/'per_gt.npz',allow_pickle=False) as data:
            check(np.array_equal(ids,data['ids']),key+' annotation ordering')
            hit = data['matches'][:,0].astype(bool)
            covered = data['overlaps'] >= .5-1e-9
        check((~hit | covered).all(),key+' hit without final box')
        info = read(root/key/'audit.json')
        for k in order:
            rows = groups[k]
            check(abs(100*hit[rows].mean()-info['slices'][k]['match50']) < 1e-6, key+' changed matches')
        return hit,covered

    @lru_cache(None)
    def proposal(key):
        with np.load(root/key/'proposal_iou.npz',allow_pickle=False) as data:
            check(np.array_equal(ids,data['ids']),key+' proposal ordering')
            return data['ious'][:,-1] >= .5

    pairs = {}
    def add(ref, keys):
        if ref in paths and (root/ref/'proposal_iou.npz').is_file():
            for key in keys:
                if key in paths and key!=ref:
                    pairs[ref,key] = None
    plan = read(root/'plan.json')
    by_config = training_index(plan['queue'],paths)
    for job in plan['queue']:
        name = job['id']
        if name not in paths:
            continue
        if job['action']=='train':
            source = job['source']
            if source=='soco':
                ref = 'n90'
            elif source=='last':
                ref = by_config.get((source,'control',job['steps'],job['seed']))
            else:
                ref = source
                add(by_config.get((source,'dense_focus',job['steps'],job['seed'])),[name])
            add(ref,[name])
        elif job['action']=='infer':
            ref = {'last':'n90','best':'b70'}.get(job['source'],job['source'])
            add(ref,[name])
            if name.startswith(('l_', 'i_')):
                add(by_config.get(('last','control',4000,job['seed'])),[name])
    add('n90', ['b70','u_binary','u_overlap','u_visible'])
    add('n90', sorted(k for k in paths if k.startswith(('box_', 'bx_', 'pair_', 'k_', 'swap_'))))
    for key, prefix in [('f_dense_focus', ('box_focus_', 'bx_focus_','k_focus_', 'pair_g')),
                        ('f_dense', ('box_dense_', 'bx_dense_','k_dense_', 'pair_h'))]:
        add(key, sorted(k for k in paths if k.startswith(prefix)))
    for job in plan['queue']:
        if job['config'].startswith('fresh_'):
            prefix = job['id'] + '_'
            add('n90',sorted(k for k in paths if k.startswith(prefix)))
    cases = [('dense','dense_focus'), ('dense','micro'), ('dense_focus','micro_focus'),
             ('dense','dense_recover'),('dense','dense_bag_tight'),('dense','dense_bag_context'),
             ('dense','dense_bag_shift'),('dense_bag_tight','dense_bag_shift'),('dense_bag_tight','dense_bag_context')]
    for (source,config,steps,seed), candidate in by_config.items():
        prefix = 'fresh_' if source=='soco' else ''
        for ref, arm in cases:
            if config==prefix+arm:
                add(by_config.get((source,prefix+ref,steps,seed)),[candidate])
    report = []
    for ref,key in pairs:
        x,covered = load(ref)
        y,_ = load(key)
        parts = changes(x,y,covered,proposal(ref))
        delta = y.astype(float)-x.astype(float)
        per_image = np.stack([np.bincount(img[groups[g]],weights=delta[groups[g]],minlength=n)
                              for g in order],axis=1)
        diff = weights @ per_image
        ratio = np.divide(diff*100., totals, out=np.full_like(diff,np.nan), where=totals>0)
        for j,group in enumerate(order):
            rows = groups[group]
            draws = ratio[len(tests):,j]
            lo,hi = np.nanpercentile(draws,[2.5,97.5])
            a,b = int(x[rows].sum()),int(y[rows].sum())
            info = dict(reference=ref,job=key,group=group,gt=len(rows),baseline_hits=a,hits=b,net=b-a)
            info.update({k:int(v[rows].sum()) for k,v in parts.items()})
            check(info['gained']-info['lost']==b-a and
                  sum(v for k,v in info.items() if k.startswith('gained_'))==info['gained']
                  and sum(v for k,v in info.items() if k.startswith('missed_'))==len(rows)-a,
                  'gain decomposition')
            info.update(delta_pp=round(ratio[0,j],5),lower_pp=round(lo,5),upper_pp=round(hi,5),
                        valid_draws=int(np.isfinite(draws).sum()))
            report.append(info)
    check(report,'no matching run pairs')
    table(root/'impact.csv',report)
    print(len(pairs),'pairs,',len(report),'comparisons')


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('base',type=Path)
    compare(cli.parse_args().base)
