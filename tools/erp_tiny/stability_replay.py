"""Paired, label-free score ablations at the same inference cost as adjacent-scale voting."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from consensus import branches, refine
from fusion import ROOT, read, load_source, merge, coco_rows
from gate import EXPERIMENT
from stability import MODES, rerank


def run(base, prefix='u'):
    images = read(ROOT / 'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    data, hashes = {}, {}
    ref = read(base / 'n90/done.json')['input_sha256']
    for key in ('n90', 's15', 's20', 's30'):
        record = read(base / key / 'done.json')
        if record['input_sha256'] != ref:
            raise ValueError('different weights')
        data[record['job']['profile']], hashes[key] = load_source(base, key, images)
    empty = np.empty((0, 6))
    code = {n: sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in ('consensus.py', 'stability.py', 'stability_replay.py', 'geometry.py',
                      'size_policy.py', 'fusion.py')}
    baseline = read(base / 'v_vote/done.json')
    for mode in ('check', *MODES):
        name = prefix + '_' + mode
        if not EXPERIMENT.fullmatch(name):
            raise ValueError('unsupported experiment name')
        folder = base / name
        job = dict(coarse='n90', detail='s15+s20+s30', policy='support',
                   selector='stability_' + mode, hashes=hashes, code=code)
        if folder.exists() and mode != 'check':
            if (folder / 'done.json').exists() and read(folder / 'done.json')['job'] == job:
                continue
            raise FileExistsError(name)
        rows, counts = [], Counter()
        start = time.perf_counter()
        for im in images:
            i, w, h = im['id'], im['width'], im['height']
            normal = data['native'].get(i, empty)
            views = branches(w, h)
            if views:
                a, b = (data[view].get(i, empty) for view in views)
                extra = np.concatenate(refine(a, b, w, h, views, 'vote'))
                output = merge(normal, extra, w, h, 'support')
                if mode != 'check':
                    output = rerank(output, (normal, a, b), ('native', *views), w, h, mode)
            else:
                output = normal
            counts.update(views)
            rows.extend(coco_rows(i, output))
        elapsed = time.perf_counter() - start
        raw = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
        result = dict(job=job, input_sha256=ref, predictions_sha256=sha256(raw).hexdigest(),
                      scale_counts=dict(counts), forward_count=len(images) + sum(counts.values()),
                      full_compute_replay=True, boxes=len(rows), merge_cpu_s=elapsed)
        if any(result[k] != baseline[k] for k in ('input_sha256', 'scale_counts', 'forward_count', 'boxes')):
            raise ValueError('not paired with the original vote experiment')
        if mode == 'check':
            if result['predictions_sha256'] != baseline['predictions_sha256']:
                raise ValueError('v_vote replay changed')
            print('v_vote verified', flush=True)
            continue
        folder.mkdir()
        (folder / 'predictions.bbox.json').write_bytes(raw)
        (folder / 'done.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
        print(name, result['forward_count'], len(rows), round(elapsed, 2), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('base', type=Path)
    cli.add_argument('--prefix', default='u')
    run(**vars(cli.parse_args()))
