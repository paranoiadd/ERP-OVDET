"""Small-object sensitivity at matched false positives per validation image (FROC)."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import annotation, check, evaluate, read, table
    from .paired import resample
except ImportError:
    from audit import annotation, check, evaluate, read, table
    from paired import resample

BUDGETS = (.05, .10, .25, .50, 1., 2., 4.)


def points(image, scores, hit, positives, weights, budgets=BUDGETS):
    """Find the last whole score group affordable in each resampled set."""
    scores, image, hit = np.asarray(scores), np.asarray(image, int), np.asarray(hit, bool)
    positives, weights = np.asarray(positives), np.asarray(weights)
    if (scores.ndim != 1 or image.shape != scores.shape or hit.shape != scores.shape
            or weights.ndim != 2 or positives.shape != weights.shape[1:]
            or np.any((image < 0) | (image >= len(positives)))
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
            or np.any(weights < 0) or weights.dtype.kind not in 'iu'
            or np.any(positives < 0) or np.any(np.bincount(image[hit], minlength=len(positives)) > positives)
            or not len(budgets) or not all(np.isfinite(x) and x >= 0 for x in budgets)):
        raise ValueError('invalid FROC inputs')
    order = np.argsort(-scores, kind='stable')
    scores, image, hit = scores[order], image[order], hit[order]
    last = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True]) if len(scores) else np.empty(0, int)
    n = weights.sum(1)
    gt = weights @ positives
    if not (np.all(n > 0) and np.all(gt > 0)):
        raise ValueError('missing images or positives')
    limits = np.floor(n[:, None]*np.array(budgets)[None, :]).astype(int)
    tp = np.zeros_like(limits)
    fp = np.zeros_like(limits)
    cutoff = np.full(limits.shape, np.inf)
    for start in range(0, len(weights), 64):
        counts = weights[start:start+64, image]
        good = (counts*hit).cumsum(1)[:, last]
        bad = (counts*~hit).cumsum(1)[:, last]
        for i, col in enumerate(bad, start):
            j = np.searchsorted(col, limits[i], side='right') - 1
            ok = j >= 0
            tp[i, ok] = good[i-start, j[ok]]
            fp[i, ok] = col[j[ok]]
            cutoff[i, ok] = scores[last[j[ok]]]
    return dict(threshold=cutoff, tp=tp, fp=fp, sensitivity=100.*tp/gt[:, None], fppi=fp/n[:, None])


def extract(folder, gt):
    """Only the 15 novel categories and detections evaluated in COCO's small area range."""
    audit = read(folder/'audit.json')
    raw = (folder/'predictions.bbox.json').read_bytes()
    check(sha256(raw).hexdigest() == audit['predictions_sha256'], 'unverified predictions')
    metrics, _, ev = evaluate(gt, json.loads(raw))
    check(abs(metrics['AP50_s'] - audit['scores']['Novel_AP50_s']) < 1e-7, 'different AP50_s')
    return population(gt, ev)


def population(gt, ev):
    """Extract small-area score groups from an already evaluated prediction set."""
    cats = {a['category_id'] for a in gt.anns.values() if a['area'] <= 1024 and not a.get('iscrowd')}
    lookup = {v:k for k,v in enumerate(sorted(gt.imgs))}
    pos = np.zeros(len(lookup), dtype=int)
    image, scores, hits = [], [], []
    for item in ev.evalImgs:
        if (item is None or item['aRng'] != ev.params.areaRng[1]
                or item['category_id'] not in cats):
            continue
        idx = lookup[item['image_id']]
        pos[idx] += (~item['gtIgnore'].astype(bool)).sum()
        keep = ~item['dtIgnore'][0].astype(bool)
        image.extend([idx]*int(keep.sum()))
        scores.extend(np.asarray(item['dtScores'])[keep])
        hits.extend(item['dtMatches'][0, keep] > 0)
    check(len(cats) == 15 and pos.sum() == 2346 and len(pos) == 1228, 'unexpected evaluation population')
    return image, scores, hits, pos


def differences(records, pairs, boot, budgets=BUDGETS):
    """Subtract the two methods on the same resampled scenes before taking quantiles."""
    rows = []
    for reference, job in sorted(set(pairs)):
        if job == reference or reference not in records or job not in records:
            continue
        a, b = records[reference], records[job]
        if a['sensitivity'].shape != b['sensitivity'].shape or a['sensitivity'].shape[1] != len(budgets):
            raise ValueError('mismatched operating points')
        d = b['sensitivity']-a['sensitivity']
        lo, hi = np.percentile(d[boot], (2.5, 97.5), axis=0)
        for j, budget in enumerate(budgets):
            rows.append(dict(reference=reference, job=job, max_fp_per_image=budget,
                             reference_tp=a['tp'][0, j], reference_fp=a['fp'][0, j],
                             tp=b['tp'][0, j], fp=b['fp'][0, j], delta_tp=b['tp'][0, j]-a['tp'][0, j],
                             delta_pp=round(d[0, j], 5), low=round(lo[j], 5), high=round(hi[j], 5),
                             draws=d[boot].shape[0]))
    return rows


def run(base, names, draws=2000):
    if len(set(names)) != len(names) or draws < 100:
        raise ValueError('expected unique names and multiple draws')
    gt = annotation('novel')
    scenarios, weights = resample(gt, draws, 'scene')
    boot = slice(len(scenarios), None)
    rows, records = [], {}
    for name in names:
        p = points(*extract(base/name, gt), weights)
        records[name] = {k:p[k] for k in ('sensitivity','tp','fp')}
        if name == names[0]:
            reference = p['sensitivity']
        d = p['sensitivity'] - reference
        lo, hi = np.percentile(d[boot], (2.5, 97.5), axis=0)
        for j, budget in enumerate(BUDGETS):
            score = p['threshold'][0, j]
            tp, fp = p['tp'][0, j], p['fp'][0, j]
            rows.append(dict(job=name, max_fp_per_image=budget, min_score=score if np.isfinite(score) else '',
                             tp=tp, fp=fp, fp_per_image=round(p['fppi'][0, j], 6),
                             precision_pct=round(100.*tp/(tp+fp), 5) if tp+fp else '',
                             recall_pct=round(p['sensitivity'][0, j], 5), reference=names[0],
                             delta_pp=round(d[0, j], 5), low=round(lo[j], 5), high=round(hi[j], 5),
                             without_sequences_pp=round(d[scenarios.index('exclude_360datasets'), j], 5),
                             draws=draws))
        print(name, 'matched', p['tp'][0].tolist(), 'FP', p['fp'][0].tolist(), flush=True)
    table(base/'operating.csv', rows)
    pairs = [f.name[:-len('_scene.json')].split('_vs_',1)
             for f in (base/'comparisons').glob('*_vs_*_scene.json')]
    pairs.extend((names[0],name) for name in names[1:])
    paired = differences(records, map(tuple,pairs), boot)
    if paired:
        table(base/'operating_effects.csv', paired)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base', type=Path)
    cli.add_argument('names', nargs='+', help='first run is the common paired reference')
    run(**vars(cli.parse_args()))
