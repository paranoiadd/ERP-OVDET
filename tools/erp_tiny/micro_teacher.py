"""Extend the existing training bank using scale consensus. No validation images are loaded."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
import time

import cv2
import numpy as np
import torch

from base_views import manifest
from geometry import canonical_short
from micro import LAYOUT, windows, augment
from teacher import digest, setup, fuse_views, RELEASES
from worker import dump, load, stamp


@torch.no_grad()
def detail(model, pipe, image, num_classes):
    h, w = image.shape[:2]
    groups = defaultdict(list)
    for name, window in windows(w, h):
        sample = pipe(dict(img=window.extract(image), img_id=0))
        pred = model.test_step(dict(inputs=[sample['inputs']], data_samples=[sample['data_samples']]))[0]
        out = pred.pred_instances.cpu()
        xyxy, valid = window.restore(out.bboxes.numpy(), margin=1.5)
        short = canonical_short(xyxy, w, h)
        scores, labels = out.scores.numpy(), out.labels.numpy()
        valid &= (short >= 2) & (short < 24) & (scores >= .10) & (labels >= 0) & (labels < num_classes)
        for i in np.flatnonzero(valid):
            # All overlapping crops at one magnification share the same vote.
            groups[int(labels[i])+1].append((xyxy[i].astype(np.float64), float(scores[i]), name))
    return [dict(category_id=label, **b) for label, rows in groups.items() for b in fuse_views(rows)]


def build(folder, job):
    if job['source'] != 'world' or job['profile'] not in ('micro_probe', 'micro_views'):
        raise ValueError('wrong teacher export configuration')
    cv2.setNumThreads(1)
    start = time.monotonic()
    probe = job['profile'] == 'micro_probe'
    images = manifest(probe)
    prior = folder.parent/'teacher'
    original, train, model, pipe = setup(folder.parent, 'cuda:0')
    parent = prior/'teacher.json'
    parent_hash = digest(parent)
    extra = load(parent)
    if (parent_hash != load(prior/'done.json')['teacher_sha256'] or
            train['images'] != extra['images'] or train['categories'] != extra['categories'] or
            extra['info']['role'] != 'training_only' or
            extra['info']['train_sha256'] != original['info']['train_sha256'] or
            extra['info']['checkpoint_sha256'] != original['info']['checkpoint_sha256']):
        raise ValueError('different training set, teacher or pseudo bank')
    source = defaultdict(list)
    for r in extra['annotations']:
        source[r['image_id']].append(r)
    counts = Counter()
    candidates = 0
    n = len(images)
    raw = folder/'micro_candidates.jsonl.gz'
    with raw.open('xb') as fp, gzip.GzipFile(fileobj=fp, mode='wb', compresslevel=4, mtime=0) as f:
        for i, im in enumerate(images, 1):
            image = cv2.imread(str(RELEASES/'v1/images/train'/im['file_name']))
            if image is None or image.shape[:2] != (im['height'], im['width']):
                raise ValueError('missing training panorama')
            items = detail(model, pipe, image, len(train['categories']))
            key = im['id']
            f.write((json.dumps(dict(image=key, boxes=items), allow_nan=False, separators=(',', ':'))+'\n').encode())
            candidates += len(items)
            source[key], diff = augment(im, source[key], items)
            counts.update(diff)
            if i == 1 or i % 50 == 0 or i == n:
                data = dict(stamp=stamp(), step=i, phase='teacher', images=n, proposals=candidates,
                            added=counts['new']+counts['promoted'], elapsed=round(time.monotonic()-start, 2))
                dump(folder/'progress.json', data)
                print(data, flush=True)
    if not probe and not counts['new']:
        raise ValueError('no corroborated tiny boxes')
    rows = [a for im in train['images'] for a in source[im['id']]]
    info = dict(extra['info'], counts=dict(Counter(r['category_id'] for r in rows)),
                parent_sha256=parent_hash, micro_complete=not probe, micro_layout=LAYOUT,
                micro_code={n:digest(Path(__file__).with_name(n)) for n in ('micro.py', 'micro_teacher.py')},
                micro_candidates_sha256=digest(raw), micro_counts=dict(counts))
    table = dict(info=info, images=train['images'], categories=train['categories'], annotations=rows)
    target = folder/'teacher.json'
    with target.open('x', encoding='utf8', newline='\n') as f:
        f.write(json.dumps(table, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
    result = dict(job=job, input_sha256=info['checkpoint_sha256'], teacher_sha256=digest(target),
                  parent_sha256=parent_hash, micro_candidates_sha256=digest(raw), counts=dict(counts),
                  images=n, boxes=len(rows), candidates=candidates, forward_count=n*sum(v[1] for v in LAYOUT),
                  runtime=round(time.monotonic()-start, 3), peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    dump(folder/'done.json', result)
    print('TINY EXPORT', result, flush=True)
