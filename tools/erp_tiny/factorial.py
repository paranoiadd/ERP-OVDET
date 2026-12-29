"""Decompose training and inference changes using paired scene draws on fixed 90k endpoints."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

try:
    from .audit import annotation, check, masks, read, save, table
    from .paired import resample
    from .student_prior import PROFILES as NESTED
    from .series import ORIGINAL, effect, measure
    from .support import classes
except ImportError:
    from audit import annotation, check, masks, read, save, table
    from paired import resample
    from student_prior import PROFILES as NESTED
    from series import ORIGINAL, effect, measure
    from support import classes


# Columns are keyed by executed profiles, not by how an output directory was named.
COLUMNS = {**{'combo_'+s:s for s in ('band30','band45','thin30','thin60','upper45','lower45','full45',
                                                  'upper30','lower30','thin_upper30','thin_lower30',
                                                  'source_band','source_thin','source_budget','source_full',
                                                  'blur_control','blur_band')},
           'combo30':'fixed3', 'combo30_box_flat':'fixed3_flat','combo30_box_sphere':'fixed3_sphere',
           'combo_multi_box_flat':'vote_flat','combo_multi_box_sphere':'vote_sphere',
           'combo_multi_box_joint':'vote_joint','native':'native', 'combo_align_odds':'align', 'combo_scene':'scene',
           'combo_multi_vote':'vote', 'combo_multi_binary':'binary', 'combo_multi_overlap':'overlap',
           'lat_mild':'mild', **{'combo_multi_quality_'+m:'quality_'+m for m in ('size','repeat','sphere','loose')}}
COLUMNS.update({profile:profile[len('combo_'):] for profile in NESTED})
PARENTS = {'dense':'world_full', 'dense_focus':'dense', 'dense_recover':'dense',
           'micro_focus':'dense_focus', 'micro':'dense'}
SLICES = ('u8', 'lt16', 'coco_small')


def experiments(base, plan):
    models = {'last':('world_full', ORIGINAL)}
    systems = {}
    for j in plan['queue']:
        name = j['id']
        f = base/name
        if not (f/'audit.json').is_file() or not (f/'collected.json').is_file():
            continue
        col = COLUMNS.get(j['profile'])
        if not col:
            continue
        done = read(f/'done.json')
        check(done['job']==j and done.get('predictions_sha256')==read(f/'audit.json')['predictions_sha256'],
              name+' stale record')
        if j['action']=='train' and j['config'].startswith('fresh_'):
            check(j['steps']==90000 and j['seed']==3407 and col=='native', name+' wrong training endpoint')
            row = j['config'][6:]
            models[name] = (row,done['checkpoint_sha256'])
        elif j['action']=='infer' and j['source'] in models:
            row, digest = models[j['source']]
            check(done['input_sha256']==digest, name+' different training checkpoint')
            if col=='native' and j['source']!='last':
                check(done['predictions_sha256']==read((base/j['source'])/'done.json')['predictions_sha256'],
                      name+' inconsistent reload')
                continue
        else:
            continue
        check((row,col) not in systems, 'duplicate model and evaluation policy '+name)
        systems[row,col] = name
    return systems


def contrasts(systems):
    for (model, col), job in systems.items():
        native = systems.get((model,'native'))
        if native and col!='native':
            yield 'inference', model, model, col, {job:1, native:-1}
        extra = ('focus',) if model=='dense_focus' else ()
        for control in dict.fromkeys(('world_full', PARENTS.get(model), *extra)):
            if not control or model==control:
                continue
            other = systems.get((control,col))
            origin = systems.get((control,'native'))
            if not other:
                continue
            yield 'training', model, control, col, {job:1, other:-1}
            if col!='native' and native and origin:
                yield 'interaction', model, control, col, {job:1, native:-1, other:-1, origin:1}


    for col in sorted({c for _, c in systems}):
        # A matched 2 x 2 contrasts the added teacher views with and without the crop.
        arms = ('dense_focus','focus','dense','world_full')
        if all((m,col) in systems for m in arms):
            coefficients = {systems[m,col]:w for m,w in zip(arms,(1,-1,-1,1))}
            yield 'density_by_crop','dense_focus','world_full',col,coefficients
            if col!='native' and all((m,'native') in systems for m in arms):
                difference = {**coefficients, **{systems[m,'native']:-w for m,w in zip(arms,(1,-1,-1,1))}}
                yield 'density_by_crop_by_inference','dense_focus','world_full',col,difference


def run(base):
    plan = read(base/'plan.json')
    export(base, plan, experiments(base, plan), contrasts)


def export(base, plan, systems, comparisons, prefix=''):
    gt = annotation('novel')
    ids, image, slices = masks(gt)
    _, meta, _ = classes(gt)
    common = np.array([bool(m['supported']) for m in meta.values() if m['small_gt']])
    tests, counts = resample(gt, 2000, 'scene')
    group_count = np.stack([np.bincount(image[slices[g]], minlength=len(gt.imgs)) for g in SLICES], axis=1)
    totals = counts @ group_count
    check((totals>0).all(), 'target group without support')
    with (base/'runtime.csv').open(encoding='utf-8-sig') as f:
        runtime = {r['job']:r for r in csv.DictReader(f)}
    # Never report the running training process's peak as inference memory.
    reloads = {j['source']:j['id'] for j in plan['queue'] if j['profile']=='native' and
               j['action']=='infer' and j['id'] in runtime and (base/j['id']/'audit.json').is_file()}
    missing = sorted({reloads.get(key, key) for key in systems.values()} - set(runtime))
    check(not missing, 'refresh runtime.py before analyzing: '+','.join(missing))
    rows, bank, budget = [], {}, {}
    for (model, policy), name in systems.items():
        measures, draws = measure(base, name, gt, counts, common)
        with np.load(base/name/'per_gt.npz', allow_pickle=False) as data:
            check(np.array_equal(data['ids'],ids), name+' instance order')
            hits = data['matches'][:, 0].astype(bool)
        per_image = np.stack([np.bincount(image[slices[g]], weights=hits[slices[g]], minlength=len(gt.imgs))
                              for g in SLICES], axis=1)
        rates = 100.*(counts @ per_image)/totals
        for i, key in enumerate(SLICES):
            check(abs(measures[key+'_match50']-rates[0, i])<1e-6, name+' hit count')
            draws[key+'_match50'] = rates[:, i]
        bank[name] = {3407:(measures, draws)}
        timing = runtime[reloads.get(name, name)]
        budget[name] = int(timing['forwards'])
        independent = timing['phase']=='infer'
        rows.append(dict(model=model, policy=policy, job=name, forwards=budget[name],
                         timing_job=timing['job'] if independent else None, gpu=timing['gpu'] if independent else None,
                         rolling_median_ms=timing['rolling_median_ms'] if independent else None,
                         peak_mib=timing['peak_mib'] if independent else None,
                         small_hits=int(hits[slices['coco_small']].sum()), **measures))
    records, compact = [], []
    for kind, model, control, policy, coef in comparisons(systems):
        record = effect(bank, coef, len(tests))
        info = dict(kind=kind, model=model, control=control, policy=policy,
                    net_forwards=sum(weight*budget[k] for k, weight in coef.items()))
        records.append({**info, **record})
        for metric in ('Novel_AP_s', 'Novel_AP50_s', 'Novel_AP50', 'Base_AP50', 'common_AP_s',
                       'common_AP50_s', 'coco_small_match50', 'lt16_match50', 'u8_match50'):
            low, high = record['scene_intervals'].get(metric, (None, None))
            compact.append(dict(**info, metric=metric, delta=record['effect'][metric]['mean'], low=low, high=high))
    check(rows and compact, 'no matched policies')
    table(base/(prefix+'systems.csv'), rows)
    table(base/(prefix+'effects.csv'), compact)
    save(base/(prefix+'effects.json'), dict(draws=2000, unit='within_source_scene', training_seed=3407,
                                           formulas=records))
    print(len(rows), 'fixed endpoints', len(records), 'matched contrasts, one training seed')


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    run(parser.parse_args().base)
