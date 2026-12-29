"""Compare detail strategies at fixed endpoints: skip small images, magnify the largest."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from detail_policy import PASSES, choose_detail, context_odds
from frozen_context import restore
from fusion import ROOT, read, load_source, merge, coco_rows
from gate import EXPERIMENT


def run(base, prefix='h'):
    if not EXPERIMENT.fullmatch(prefix+'_single'):
        raise ValueError('experiment prefix')
    jobs = [('single','double',False), ('latitude','lat_focus',False), ('cut','lat_cut',False),
            ('tiles','flat2',False), ('odds','large',True), ('tiles_odds','flat2',True)]
    data, sources, hashes = {}, {}, {}
    images = read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    # Class order is taken from training metadata, not from validation instances.
    train = read(ROOT/'data/four_datasets_merge/releases/v2/annotations/train_base.json')
    ctx, identity = restore(base/'context_all.json', [c['name'] for c in train['categories']])
    ref = read(base/'n90/done.json')['input_sha256']
    for name in ('n90','s15','s20','s30','lat_focus','lat_cut','flat2'):
        result = read(base/name/'done.json')
        if result['input_sha256'] != ref:
            raise ValueError('different weights')
        view = result['job']['profile']
        sources[view] = name
        data[view], hashes[view] = load_source(base,name,images)
    empty = np.empty((0,6))
    for suffix, middle, odds in jobs:
        folder = base/(prefix+'_'+suffix)
        settings = dict(coarse='n90', detail=sources[middle]+'+s30', policy='support',
                        selector='resolution_'+middle+('_odds' if odds else ''),
                        hashes={k:hashes[k] for k in ('native',middle,'triple')},
                        context=identity if odds else None,
                        code={n:sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                              for n in ('detail_policy.py','detail_replay.py','context.py','frozen_context.py',
                                        'size_policy.py','fusion.py','geometry.py')})
        if folder.exists():
            if (folder/'done.json').is_file() and read(folder/'done.json')['job']==settings:
                continue
            raise FileExistsError(folder)
        counts = Counter()
        rows = []
        t = time.perf_counter()
        for im in images:
            i,w,h = im['id'],im['width'],im['height']
            which = choose_detail(w,h,middle)
            counts[which] += 1
            normal = data['native'].get(i,empty)
            if which == 'native':
                detections = normal
            else:
                extra = data[which].get(i,empty)
                if odds:
                    extra = context_odds(ctx,normal,extra)
                detections = merge(normal,extra,w,h,'support')
            rows.extend(coco_rows(i,detections))
        elapsed = time.perf_counter()-t
        raw = json.dumps(rows,separators=(',',':'),allow_nan=False).encode()
        result = dict(job=settings,input_sha256=ref,predictions_sha256=sha256(raw).hexdigest(),
                      scale_counts=dict(counts), forward_count=len(images)+sum(n*PASSES[v] for v,n in counts.items()),
                      full_compute_replay=True, boxes=len(rows), merge_cpu_s=elapsed)
        folder.mkdir()
        (folder/'predictions.bbox.json').write_bytes(raw)
        (folder/'done.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
        print(folder.name,len(rows),dict(counts),result['forward_count'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('--prefix',default='h')
    run(**vars(parser.parse_args()))
