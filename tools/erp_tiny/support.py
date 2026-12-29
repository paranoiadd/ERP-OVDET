"""Per-class support and sensitivity of small-object macro averages to rare classes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import V2, annotation, check, read, table
except ImportError:
    from audit import V2, annotation, check, read, table


def classes(gt):
    manifest = (V2.parent/'v1/manifests/image_id_map.jsonl').read_bytes()
    split = read(V2/'manifests/split_rules.json')
    check(sha256(manifest).hexdigest() == split['parent_checksums_sha256']['manifests/image_id_map.jsonl'],
          'unknown scene IDs')
    records = [json.loads(line) for line in manifest.splitlines()]
    scenes = {r['image_id']: (r['source'], r['group_id']) for r in records
              if r['split'] == 'val' and r['exported']}
    check(set(scenes) == set(gt.imgs), 'incorrect split')
    threshold = split['thresholds']['min_val_groups']
    columns = {}
    keys = sorted(gt.anns)
    inds = {g: n for n, g in enumerate(keys)}
    small = {}
    for cat in sorted({a['category_id'] for a in gt.anns.values()}):
        name = gt.cats[cat]['name']
        boxes = [a for a in gt.anns.values() if a['category_id'] == cat and not a.get('iscrowd')]
        tiny = [a for a in boxes if a['area'] <= 1024]
        small[name] = np.array([inds[a['id']] for a in tiny], dtype=np.int32)
        images = {a['image_id'] for a in tiny}
        groups = {scenes[k] for k in images}
        columns[name] = dict(category=name, id=cat, gt=len(boxes), small_gt=len(tiny),
                             small_images=len(images), small_scenes=len(groups),
                             supported=int(len(groups) >= threshold))
    check(len(columns)==18 and sum(r['small_gt'] for r in columns.values())==2346, 'unexpected supports')
    return keys, columns, small


def report(root):
    ids, meta, small = classes(annotation('novel'))
    common = [c for c, d in meta.items() if d['supported']]
    eligible = [c for c, d in meta.items() if d['small_gt']]
    details, summary = [], []
    for audit in sorted(root.glob('*/audit.json')):
        folder = audit.parent
        job = folder.name
        data = read(audit)
        with np.load(folder/'per_gt.npz') as f:
            check(np.array_equal(f['ids'], ids), 'GT ordering')
            hit = f['matches'][:, 0]
        by_class = data['classes']
        for c in meta:
            details.append(dict(job=job, **meta[c], **by_class[c], small_hits=int(hit[small[c]].sum())))
        row = dict(job=job, classes=len(eligible), common=len(common))
        for metric in ('AP_s', 'AP50_s'):
            a = np.array([by_class[c][metric] for c in eligible])
            b = np.array([by_class[c][metric] for c in common])
            check(abs(a.mean()-data['scores']['Novel_'+metric]) < 1e-7, 'wrong support')
            row[metric] = round(a.mean(), 6)
            row[metric+'_common'] = round(b.mean(), 6)
            row[metric+'_median'] = round(np.median(a), 6)
            row[metric+'_gt_weighted'] = round(np.average(a, weights=[meta[c]['small_gt'] for c in eligible]), 6)
        row['small_hits'] = sum(int(hit[small[c]].sum()) for c in eligible)
        row['common_hits'] = sum(int(hit[small[c]].sum()) for c in common)
        row['common_gt'] = sum(meta[c]['small_gt'] for c in common)
        row['Novel_AP50'] = round(data['scores']['Novel_AP50'], 6)
        row['Base_AP50'] = round(data['scores']['Base_AP50'], 6)
        summary.append(row)
    table(root/'classes.csv', details)
    table(root/'summary.csv', summary)
    print(len(summary), 'prediction sets, common classes', len(common), ', '.join(common))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('root', type=Path)
    report(parser.parse_args().root)
