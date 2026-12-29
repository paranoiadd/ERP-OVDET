"""Matched fine-tuning seeds and paired scene effects. Never pool detections across seeds."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from .audit import annotation, check, read, save, table
    from .paired import compute, resample
    from .support import classes
except ImportError:
    from audit import annotation, check, read, save, table
    from paired import compute, resample
    from support import classes


ARMS = ('control','dense','recover','dense_recover','focus','dense_focus')
CONTRASTS = {
    **{a+'_vs_control': {a: 1, 'control': -1} for a in ARMS[1:]},
    'recover_given_dense': {'dense_recover': 1, 'dense': -1},
    'focus_given_dense': {'dense_focus': 1, 'dense': -1},
    'dense_given_recover': {'dense_recover': 1, 'recover': -1},
    'dense_given_focus': {'dense_focus': 1, 'focus': -1},
    'interaction_recover': {'dense_recover': 1, 'dense': -1, 'recover': -1, 'control': 1},
    'interaction_focus': {'dense_focus': 1, 'dense': -1, 'focus': -1, 'control': 1},
}
ORIGINAL = '3be3c623ad6692d505a6e4b02a34d29881be6613063132a3a0ca507853b59b44'


def measure(root, name, gt, counts, common):
    info = read(root/name/'audit.json')
    summary = info['scores']
    metrics = {k:summary[k] for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP50','Base_AP50','Novel_AP','Novel_AP75')}
    metrics.update({k+'_match50':info['slices'][k]['match50'] for k in ('u8','lt16','lt32','ge32','coco_small')})
    draws = {}
    for metric, values in compute(root, name, gt, counts, 'scene').items():
        draws['Novel_'+metric] = np.nanmean(values, axis=0)
        if metric in ('AP_s','AP50_s'):
            key = 'common_'+metric
            draws[key] = np.nanmean(values[common], axis=0)
            metrics[key] = float(draws[key][0])
        check(abs(metrics['Novel_'+metric]-draws['Novel_'+metric][0]) < 1e-6, 'incorrect full sample')
    return metrics, draws


def effect(records, coefficients, n_tests):
    """Average paired effects by seed, using the very same scene draws for all models."""
    seeds = sorted(set.intersection(*(set(records[arm]) for arm in coefficients)))
    if not seeds:
        return None
    check(sum(coefficients.values()) == 0, 'contrasts must have zero sum')
    example = records[next(iter(coefficients))][seeds[0]]
    levels, draws = {}, {}
    for key in example[0]:
        values = np.array([sum(scale * records[arm][seed][0][key]
                               for arm, scale in coefficients.items()) for seed in seeds])
        levels[key] = dict(mean=float(values.mean()), per_seed=values.tolist(),
                           sd=float(values.std(ddof=1)) if len(seeds)>1 else None)
    for key in example[1]:
        diffs = np.stack([sum(scale * records[arm][seed][1][key]
                              for arm, scale in coefficients.items()) for seed in seeds])
        aggregate = diffs.mean(axis=0)
        check(abs(aggregate[0]-levels[key]['mean']) < 1e-6, 'bootstrapped value mismatch')
        draws[key] = np.percentile(aggregate[n_tests:], [2.5,97.5]).tolist()
    return dict(arms=coefficients, matched_seeds=seeds, effect=levels, scene_intervals=draws)


def summarize(root):
    gt = annotation('novel')
    _, meta, _ = classes(gt)
    common = np.array([bool(m['supported']) for m in meta.values() if m['small_gt']])
    tests, counts = resample(gt, 2000, 'scene')
    records = defaultdict(dict)
    rows = []
    for setting in read(root/'plan.json')['queue']:
        name, arm, seed = setting['id'], setting['config'], setting['seed']
        if (setting['action']!='train' or setting['source']!='last' or arm not in ARMS or setting['steps']!=4000
                or not (root/name/'audit.json').is_file()):
            continue
        done = read(root/name/'done.json')
        check(done['input_sha256']==ORIGINAL and done['job']==setting, 'not the fixed 90k source')
        check(seed not in records[arm], 'more than one result for the same method and seed')
        values, predictions = measure(root,name,gt,counts,common)
        records[arm][seed] = (values,predictions)
        rows.append(dict(job=name, arm=arm, seed=seed, optimizer_steps=done['optimizer_updates'],
                         **{k:round(v,6) for k,v in values.items()}))
    effects = {}
    for key, coef in CONTRASTS.items():
        item = effect(records,coef,len(tests))
        if item:
            effects[key] = item
    n = {arm:len(records[arm]) for arm in ARMS}
    result = dict(seed_role='fine_tune_only', source=ORIGINAL, completed=n,
                  draws=2000, scope='within_source_scene', effects=effects)
    save(root/'experiments.json', result)
    table(root/'repeat.csv', rows)
    print('matched validation', n)
    for key in ('dense_vs_control','dense_recover_vs_control','dense_focus_vs_control'):
        if key in effects:
            x = effects[key]
            print(key, x['matched_seeds'], [round(x['effect'][k]['mean'],3)
                  for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP50','Base_AP50','lt16_match50','common_AP_s')])


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('root',type=Path)
    summarize(parser.parse_args().root)
