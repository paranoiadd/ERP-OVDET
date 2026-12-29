"""Keep the end-to-end geometry and category set fixed while varying the context model."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from angular import estimates
from context import OLD_DIGEST, TRAIN
from fusion import ROOT, coco_rows, load_source, read
from gate import EXPERIMENT


def run(base, prefix='ang'):
    images = read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    modes = estimates()
    inputs = ('n90', 'e_scene', 'e_vote')
    rows, ids, meta = {}, {}, {}
    for key in inputs:
        meta[key] = read(base/key/'done.json')
        rows[key], ids[key] = load_source(base, key, images)
        if meta[key]['input_sha256'] != meta['n90']['input_sha256']:
            raise ValueError('weight mismatch')
    code = {k:sha256(Path(__file__).with_name(k).read_bytes()).hexdigest() for k in
            ('angular.py','angular_replay.py','context.py','geometry.py','fusion.py')}
    policies = [(mode, 'e_scene', mode) for mode in modes]
    policies.extend([('native', 'n90', 'sphere'), ('vote', 'e_vote', 'sphere')])
    empty = np.empty((0,6))
    for label, source, mode in policies:
        name = prefix+'_'+label
        if not EXPERIMENT.fullmatch(name):
            raise ValueError('bad key')
        folder = base/name
        model = modes[mode]
        job = dict(coarse='n90', detail=source, policy='angular', selector=mode, hashes=ids, code=code,
                   lookup_sha256=sha256(model.lift.astype('<f8').tobytes()+model.usable.tobytes()).hexdigest(),
                   teacher=OLD_DIGEST, train=sha256(TRAIN.read_bytes()).hexdigest())
        if folder.exists():
            if (folder/'done.json').exists() and read(folder/'done.json')['job'] == job:
                continue
            raise FileExistsError(name)
        output = []
        modified = 0
        start = time.perf_counter()
        for im in images:
            i, w, h = im['id'], im['width'], im['height']
            original = rows[source].get(i, empty)
            y = model.rerank(original, rows['n90'].get(i, empty), w, h)
            if len(y) != len(original):
                raise ValueError('candidate count changed')
            modified += int(not np.array_equal(y, original))
            output.extend(coco_rows(i, y))
        seconds = time.perf_counter()-start
        raw = json.dumps(output, separators=(',',':'), allow_nan=False).encode()
        data = dict(job=job, input_sha256=meta[source]['input_sha256'], predictions_sha256=sha256(raw).hexdigest(),
                    boxes=len(output), reranked_images=modified, merge_cpu_s=seconds,
                    same_candidates_as=source, full_compute_replay=True)
        folder.mkdir()
        (folder/'predictions.bbox.json').write_bytes(raw)
        (folder/'done.json').write_text(json.dumps(data, indent=2)+'\n', encoding='utf8')
        print(name,len(output),modified,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('base', type=Path)
    cli.add_argument('--prefix', default='ang')
    run(**vars(cli.parse_args()))
