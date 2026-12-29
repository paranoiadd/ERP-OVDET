"""How much *new* teacher supervision has a match on the human-labeled training subset?"""
from argparse import ArgumentParser
from collections import defaultdict, Counter
from pathlib import Path

from teacher_audit import TRAIN, OLD, SPLIT, key, digest, read, reliable, canonical_short
from tools.audit_erp_world import xywh_iou
from audit import table


def counts(path, baseline=OLD):
    teacher = read(path)
    train = read(TRAIN)
    if (teacher['info']['train_sha256'] != digest(TRAIN) or teacher['images'] != train['images']
            or teacher['info']['source_sha256'] != digest(OLD)
            or digest(path) != read(path.parent/'done.json')['teacher_sha256']):
        raise ValueError('wrong training teacher')
    novel = {i for cohort in read(SPLIT)['cohorts'].values() for i in cohort}
    targets = defaultdict(list)
    for row in train['annotations']:
        if row['category_id'] in novel:
            raise ValueError('novel manual training label')
        if not row.get('iscrowd'):
            targets[row['image_id']].append(row)
    images = {im['id']: im for im in train['images']}
    if baseline!=OLD and digest(baseline)!=teacher['info'].get('parent_sha256'):
        raise ValueError('unexpected teacher for the incremental comparison')
    old = [r for r in read(baseline)['annotations'] if reliable(r)]
    remaining = Counter(key(r) for r in old)
    added = []
    for row in teacher['annotations']:
        if not reliable(row):
            continue
        if remaining[key(row)]:
            remaining[key(row)] -= 1
        else:
            added.append(row)
    if any(remaining.values()):
        raise ValueError('missing original positive')
    matched = set()
    totals = defaultdict(Counter)
    covered = defaultdict(set)
    for phase, rows in [('old',old), ('added',added)]:
        # Old boxes have first claim so that the second pass measures *incremental* matches.
        for row in sorted(rows, key=lambda r: -r['score']):
            cat, i = row['category_id'], row['image_id']
            x,y,w,h = row['bbox']
            im = images[i]
            side = canonical_short([[x,y,x+w,y+h]], im['width'], im['height'])[0]
            keys = ['all'] + ['lt'+str(t) for t in (8,16,32) if side < t]
            group = 'novel' if cat in novel else 'base'
            metrics = dict(boxes=1, multiview=int(len(set(row['views']))>1))
            if cat not in novel:
                scores = [(xywh_iou(row['bbox'],g['bbox']), g['id'])
                          for g in targets[i] if g['category_id'] == cat]
                best = max([s for s,_ in scores], default=0)
                free = [(s,b) for s,b in scores if s>=.5 and b not in matched]
                if free:
                    matched.add(max(free)[1])
                metrics.update(any50=int(best>=.5), any75=int(best>=.75), unique50=int(bool(free)))
            for size in keys:
                k = (phase, group, size)
                totals[k].update(metrics)
                covered[k].add(i)
    output = []
    for k, values in sorted(totals.items()):
        phase, group, size = k
        item = dict(phase=phase, labels=group, size=size, boxes=values['boxes'],
                    images=len(covered[k]), multiview=values['multiview'])
        for m in ('any50','any75','unique50'):
            item[m] = values[m] if group == 'base' else None
            item[m+'_pct'] = round(100*values[m]/values['boxes'], 4) if group == 'base' else None
        output.append(item)
    return output


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('--teacher',default='teacher')
    args = parser.parse_args()
    rows = counts(args.base/args.teacher/'teacher.json')
    table(args.base/'agreement.csv',rows)
    for item in rows:
        if item['phase']=='added':
            print(item['labels'],item['size'],item['boxes'],item['images'],item['any50_pct'],item['unique50_pct'])
