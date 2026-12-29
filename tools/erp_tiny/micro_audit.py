"""Rebuild the added positives from cached zoom votes. Never inspect validation data."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path

from teacher_audit import OLD, SPLIT, read, digest, examine
from added_pseudo import counts
from audit import save, table
from base_views import manifest
from micro import augment


def verify(base, probe=False):
    folder = base/('micro_probe' if probe else 'micro')
    record = read(folder/'done.json')
    path = folder/'teacher.json'
    raw = folder/'micro_candidates.jsonl.gz'
    source = base/'teacher/teacher.json'
    parent = read(source)
    data = read(path)
    if not (digest(source)==record['parent_sha256']==read(source.parent/'done.json')['teacher_sha256']
            and digest(path)==record['teacher_sha256'] and digest(raw)==record['micro_candidates_sha256']
            and data['info']['micro_complete']==(not probe) and data['info']['source_sha256']==digest(OLD)
            and data['images']==parent['images'] and data['categories']==parent['categories']):
        raise ValueError('teacher provenance')
    for name, h in data['info']['micro_code'].items():
        if name not in ('micro.py', 'micro_teacher.py') or sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()!=h:
            raise ValueError('use the executed window and consensus implementation')
    images = manifest(probe)
    old = defaultdict(list)
    for r in parent['annotations']:
        old[r['image_id']].append(r)
    totals = Counter()
    n = 0
    with gzip.open(raw, 'rt', encoding='utf8') as f:
        for im in images:
            line = json.loads(next(f))
            if line['image']!=im['id']:
                raise ValueError('unexpected training image order')
            n += len(line['boxes'])
            k = im['id']
            old[k], delta = augment(im, old[k], line['boxes'])
            totals.update(delta)
        if f.read():
            raise ValueError('unexpected extra training images')
    rows = [r for im in data['images'] for r in old[im['id']]]
    if (n!=record['candidates'] or dict(totals)!=record['counts'] or
            len(images)!=record['images'] or rows!=data['annotations']):
        raise ValueError('teacher reconstruction failed')
    print(folder.name, len(images), 'images', n, 'candidates', dict(totals), flush=True)
    if probe:
        return
    novel = {i for group in read(SPLIT)['cohorts'].values() for i in group}
    results = examine(path, novel, parent['annotations'])
    if results['added_positives_all_classes'] != totals['new']+totals['promoted']:
        raise ValueError('incremental positives')
    results.update(parent_sha256=digest(source), vote_counts=dict(totals), candidates=n)
    save(base/'micro_audit.json', results)
    agreement = counts(path, source)
    table(base/'agreement_micro.csv', agreement)
    print('novel', results['novel_reliable'], results['novel_lt16_classes'])
    for item in agreement:
        if item['phase']=='added':
            print(item['labels'],item['size'],item['boxes'],item['images'],item['any50_pct'],item['unique50_pct'])


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base', type=Path)
    cli.add_argument('--probe', action='store_true')
    verify(**vars(cli.parse_args()))
