"""Post-hoc accounting of small detections. No statistics are read by the predictor."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import annotation, check, evaluate, read, table
    from .fusion import intersection
except ImportError:
    from audit import annotation, check, evaluate, read, table
    from fusion import intersection


OUTCOMES = ('matched', 'repeated', 'other_class', 'imprecise', 'weak_overlap', 'unexplained')


def classify(iou, labels, category, matched):
    if matched:
        return 'matched'
    same = labels == category
    if np.any((iou >= .5) & same):
        return 'repeated'
    if np.any((iou >= .5) & ~same):
        return 'other_class'
    if np.any((iou >= .1) & same):
        return 'imprecise'
    return 'weak_overlap' if np.any(iou >= .1) else 'unexplained'


def xyxy(items):
    b = np.asarray([d['bbox'] for d in items], dtype=np.float64).reshape(-1, 4)
    b[:, 2:] += b[:, :2]
    return b


def inspect(base, name, novel, full):
    folder = base/name
    audit = read(folder/'audit.json')
    raw = (folder/'predictions.bbox.json').read_bytes()
    check(sha256(raw).hexdigest() == audit['predictions_sha256'], 'prediction digest')
    metrics, _, ev = evaluate(novel, json.loads(raw))
    check(abs(metrics['AP_s'] - audit['scores']['Novel_AP_s']) < 1e-7, 'AP mismatch')
    groups = defaultdict(Counter)
    positive = {r['category_id'] for r in novel.anns.values() if r['area'] <= 1024}
    # Include only detections considered by COCO's AP50 for the small area range.
    for sample in ev.evalImgs:
        if (sample is None or sample['aRng'] != ev.params.areaRng[1]
                or sample['category_id'] not in positive):
            continue
        c = sample['category_id']
        truth = full.imgToAnns[sample['image_id']]
        labs = np.array([a['category_id'] for a in truth])
        mask = ~sample['dtIgnore'][0].astype(bool)
        detections = [ev.cocoDt.anns[i] for i, keep in zip(sample['dtIds'], mask) if keep]
        hits = sample['dtMatches'][0, mask] > 0
        if not detections:
            continue
        overlaps = intersection(xyxy(detections), xyxy(truth))
        for det, hit, iou in zip(detections, hits, overlaps):
            score = det['score']
            category = classify(iou, labs, c, hit)
            for key in ('all', novel.cats[c]['name']):
                for floor in (.01, .05, .10, .25, .50):
                    if score >= floor:
                        groups[key, floor][category] += 1
    rows = []
    for (group, floor), totals in sorted(groups.items()):
        n = sum(totals.values())
        rows.append(dict(job=name, category=group, score_min=floor, count=n,
                         **{k: totals[k] for k in OUTCOMES},
                         precision_pct=round(100 * totals['matched']/n, 5)))
    check(sum(r['matched'] for r in rows if r['score_min'] == .01 and r['category'] != 'all')
          == groups['all', .01]['matched'], 'class totals')
    return rows


def report(base, keys):
    novel = annotation('novel')
    full = annotation('full')
    rows = []
    for key in keys:
        data = inspect(base, key, novel, full)
        rows.extend(data)
        print(key, [(r['score_min'], r['matched'], r['count'], round(r['precision_pct'], 2))
                    for r in data if r['category'] == 'all'], flush=True)
    table(base/'reliability.csv', rows)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('base', type=Path)
    parser.add_argument('keys', nargs='+')
    args = parser.parse_args()
    report(args.base, args.keys)
