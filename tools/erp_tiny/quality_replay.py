"""Evaluate ranking changes at identical student outputs and the same three-view budget."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

try:
    from .consensus import branches
    from .fusion import ROOT, load_source, read, coco_rows
    from .gate import EXPERIMENT
    from .quality import COLUMNS, features, vote, rank, load_table
    from .size_policy import SIZES
except ImportError:
    from consensus import branches
    from fusion import ROOT, load_source, read, coco_rows
    from gate import EXPERIMENT
    from quality import COLUMNS, features, vote, rank, load_table
    from size_policy import SIZES


INPUTS = dict(orig=('n90', 's15', 's20', 's30'),
              focus=('f_dense_focus_check', 'g_s15', 'g_s20', 'g_s30'),
              dense=('f_dense_check', 'h_s15', 'h_s20', 'h_s30'))


def sources(base, bundle):
    images = read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    data, hashes, weights = {}, {}, set()
    for key, name in zip(SIZES, INPUTS[bundle]):
        item = read(base/name/'done.json')
        if item['job']['profile'] != key or item['job']['action'] != 'infer':
            raise ValueError('wrong scale inputs')
        weights.add(item['input_sha256'])
        data[key], hashes[name] = load_source(base, name, images)
    if len(weights) != 1 or len(hashes) != 4:
        raise ValueError('expected one checkpoint and four independent caches')
    return images, data, hashes, weights.pop()


def prereq(base, bundle, checking):
    table, digest = ({}, None) if checking else load_table(base/'quality.json')
    images, data, hashes, ref = sources(base, bundle)
    coarse, *detail = INPUTS[bundle]
    code = {f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ('quality_replay.py', 'quality.py', 'stability.py', 'size_policy.py',
                      'geometry.py', 'fusion.py', 'consensus.py')}
    params = dict(coarse=coarse, detail='+'.join(detail), policy='support', hashes=hashes, code=code)
    return table, digest, images, data, ref, params


def baseline(rows, target):
    if len(rows) != len(target):
        raise ValueError('different reference candidate count')
    max_shift = max_score = 0.
    for p, q in zip(rows, target):
        if (p['image_id'], p['category_id']) != (q['image_id'], q['category_id']):
            raise ValueError('changed class or sequence')
        max_shift = max(max_shift, max(abs(a-b) for a, b in zip(p['bbox'], q['bbox'])))
        max_score = max(max_score, abs(p['score']-q['score']))
    if max_shift >= .001 or max_score >= 1.e-6:
        raise ValueError('offline vote and live inference differ')
    return max_shift, max_score


def run(base, bundle='orig', prefix='k', checking=False):
    table, digest, images, data, ref, params = prereq(base, bundle, checking)
    names = dict(orig='e_vote', focus='f_dense_focus_vote', dense='f_dense_vote')
    anchor = names[bundle]
    recorded = read(base/anchor/'done.json')
    src = (base/anchor/'predictions.bbox.json').read_bytes()
    if recorded['input_sha256'] != ref or sha256(src).hexdigest() != recorded['predictions_sha256']:
        raise ValueError('wrong matched control')
    meta = {}
    for mode in table:
        name = prefix+'_'+bundle+'_'+mode
        if not EXPERIMENT.fullmatch(name):
            raise ValueError('invalid experiment name')
        folder = base/name
        job = dict(params, selector='base_quality_'+mode, calibration_sha256=digest)
        if folder.exists():
            old = read(folder/'done.json')
            if old['job'] == job and old['predictions_sha256'] == sha256((folder/'predictions.bbox.json').read_bytes()).hexdigest():
                continue
            raise FileExistsError(name)
        meta[mode] = folder, job
    if not meta and not checking:
        print(bundle, 'up to date')
        return
    rows = {k:[] for k in (*meta, 'vote')}
    empty = np.empty((0, 6))
    forwards = 0
    begin = time.perf_counter()
    for im in images:
        i, w, h = im['id'], im['width'], im['height']
        views = ('native', *branches(w,h))
        raw = tuple(data[v].get(i, empty) for v in views)
        det = vote(raw, views, w, h)
        rows['vote'].extend(coco_rows(i, det))
        forwards += len(views)
        if len(raw) > 1:
            x = features(det, raw, views, w, h)
            if checking:
                np.testing.assert_array_equal(det, rank(det, x, np.zeros(len(COLUMNS))))
        for mode in meta:
            det2 = rank(det, x, table[mode]) if len(raw)>1 else det
            # The detector emits float32 scores after sorting. This matters at ties.
            det2=det2.copy()
            det2[:,1]=det2[:,1].astype(np.float32)
            rows[mode].extend(coco_rows(i, det2))
    elapsed = time.perf_counter()-begin
    diff = baseline(rows['vote'], json.loads(src))
    print(bundle, forwards, 'forwards,', len(rows['vote']), 'candidates, maximum bbox/score deviation', diff)
    for mode, (folder, job) in meta.items():
        blob = json.dumps(rows[mode], separators=(',', ':'), allow_nan=False).encode()
        result = dict(job=job, input_sha256=ref, predictions_sha256=sha256(blob).hexdigest(),
                      control=anchor, max_vote_error=diff, forward_count=forwards, boxes=len(rows[mode]),
                      shared_replay_cpu_s=elapsed, full_compute_replay=True)
        folder.mkdir()
        (folder/'predictions.bbox.json').write_bytes(blob)
        (folder/'done.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
        print(folder.name, result['boxes'])


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base', type=Path)
    cli.add_argument('--bundle', choices=list(INPUTS), default='orig')
    cli.add_argument('--prefix', default='k')
    cli.add_argument('--checking', action='store_true')
    run(**vars(cli.parse_args()))
