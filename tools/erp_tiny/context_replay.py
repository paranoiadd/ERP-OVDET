"""Offline ablation of scene context with identical global and detail detections."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from context import Context, TEACHER, TRAIN
from fusion import ROOT, read, load_source, merge, coco_rows
from gate import EXPERIMENT
from size_policy import choose_size


def replay(base, name, main, extra, mode):
    if not all(EXPERIMENT.fullmatch(k) for k in [name, main] + extra) or len(extra) not in (1, 3):
        raise ValueError('use one detail profile or large/double/triple')
    images = read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    data = {}
    hashes = {}
    checkpoint = None
    for key in [main] + extra:
        meta = read(base/key/'done.json')
        if checkpoint is None:
            checkpoint = meta['input_sha256']
        if checkpoint != meta['input_sha256']:
            raise ValueError('use one set of detector weights')
        profile = meta['job']['profile']
        data[profile], hashes[key] = load_source(base, key, images)
    profiles = list(data)
    if len(profiles) != 1+len(extra) or profiles[0] != 'native':
        raise ValueError('provide distinct profiles, starting with the whole image')
    adaptive = len(extra) > 1
    if adaptive and profiles != ['native','large','double','triple']:
        raise ValueError('bad resolution order')
    model = Context.from_training(mode) if mode != 'none' else None
    settings = dict(coarse=main, detail='+'.join(extra), policy='support', hashes=hashes,
                    selector=('resolution_triple+' if adaptive else '')+'context_'+mode,
                    train_sha256=sha256(TRAIN.read_bytes()).hexdigest(),
                    teacher_sha256=sha256(TEACHER.read_bytes()).hexdigest(),
                    code={f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                          for f in ('context.py','context_replay.py','size_policy.py','fusion.py','geometry.py')})
    folder = base/name
    if folder.exists():
        if (folder/'done.json').exists() and read(folder/'done.json')['job'] == settings:
            return
        raise FileExistsError('use a new ID for changed inputs')
    start = time.perf_counter()
    rows, counts = [], Counter()
    empty = np.empty((0, 6))
    for im in images:
        k, w, h = im['id'], im['width'], im['height']
        choice = choose_size(w, h, 'triple', True) if adaptive else profiles[1]
        counts[choice] += 1
        main_boxes = data['native'].get(k, empty)
        result = main_boxes
        if choice != 'native':
            detail = data[choice].get(k, empty)
            if model is not None:
                detail = model.apply(main_boxes, detail)
            result = merge(main_boxes, detail, w, h, 'support')
        rows.extend(coco_rows(k, result))
    elapsed = time.perf_counter() - start
    raw = json.dumps(rows, separators=(',',':'), allow_nan=False).encode()
    result = dict(job=settings, input_sha256=checkpoint, predictions_sha256=sha256(raw).hexdigest(),
                  boxes=len(rows), scale_counts=dict(counts), merge_cpu_s=elapsed, full_compute_replay=True)
    folder.mkdir()
    (folder/'predictions.bbox.json').write_bytes(raw)
    (folder/'done.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(name, len(rows), dict(counts), round(elapsed, 3), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base', type=Path)
    parser.add_argument('name')
    parser.add_argument('main')
    parser.add_argument('extra', nargs='+')
    parser.add_argument('--mode', choices=['none', 'all', 'base', 'shuffle'], default='all')
    replay(**vars(parser.parse_args()))
