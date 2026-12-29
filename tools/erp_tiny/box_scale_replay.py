"""Use the nested scales of one student. Replay fusion cannot establish latency."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from box_scale import combine
from consensus import branches
from fusion import ROOT, read, load_source, coco_rows
from gate import EXPERIMENT
from size_policy import choose_size


def run(base, stem='e', prefix='box'):
    if not EXPERIMENT.fullmatch(prefix) or stem not in ('e','f_dense','f_dense_focus'):
        raise ValueError('unexpected run identity')
    primary = 'e_align_odds' if stem == 'e' else stem+'_align'
    scene, vote = stem+'_scene', stem+'_vote'
    overlap = 'u_overlap' if stem == 'e' else stem+'_overlap'
    images = read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    weights = read(base/primary/'done.json')['input_sha256']
    data, ids = {}, {}
    for key in (primary, vote, overlap):
        if read(base/key/'done.json')['input_sha256'] != weights:
            raise ValueError('unpaired experiment')
        data[key], ids[key] = load_source(base,key,images)
    low = read(base/primary/'timing.json')['choices']
    high = read(base/vote/'timing.json')['choices']
    route = read(base/scene/'timing.json')['choices']
    if read(base/scene/'done.json')['input_sha256'] != weights:
        raise ValueError('route from a different student')
    for img in images:
        i,w,h = str(img['id']),img['width'],img['height']
        views = tuple(high[i])
        valid = (low[i],'adjacent') if low[i] in ('large','double') else (low[i],)
        if (low[i] != choose_size(w,h,'triple') or views != branches(w,h)
                or route[i] not in valid or (low[i]!='native' and low[i] not in views)):
            raise ValueError('incompatible scale decisions')
    empty = np.empty((0,6))
    code = {f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in
            ('box_scale_replay.py','box_scale.py','consensus.py','fusion.py','stability.py',
             'geometry.py','size_policy.py')}
    for detail, kind in ((vote,'vote'),(overlap,'overlap')):
        for label, mode, routed in (('equal','equal',False),('size','size',False),('scene','size',True)):
            name = prefix+'_'+kind+'_'+label
            if not EXPERIMENT.fullmatch(name):
                raise ValueError('invalid output key')
            folder = base/name
            job = dict(coarse=primary,detail=detail,policy='box_scale',selector=label,code=code,
                       hashes={k:ids[k] for k in (primary,detail)},
                       choices_sha256=sha256((base/scene/'timing.json').read_bytes()).hexdigest() if routed else None)
            if folder.exists():
                if (folder/'done.json').exists() and read(folder/'done.json')['job']==job:
                    continue
                raise FileExistsError(name)
            output = []
            passes = 0
            start = time.perf_counter()
            for im in images:
                i,w,h = im['id'],im['width'],im['height']
                basic = data[primary].get(i,empty)
                extra = data[detail].get(i,empty)
                if not routed or route[str(i)]=='adjacent':
                    y = combine(basic,extra,w,h,mode)
                    passes += 1+len(high[str(i)])
                else:
                    y = basic
                    passes += 1+int(low[str(i)]!='native')
                output.extend(coco_rows(i,y))
            elapsed = time.perf_counter()-start
            raw = json.dumps(output,separators=(',',':'),allow_nan=False).encode()
            result = dict(job=job,input_sha256=weights,boxes=len(output),
                          predictions_sha256=sha256(raw).hexdigest(),merge_cpu_s=elapsed,
                          forward_count=passes,full_compute_replay=True)
            folder.mkdir()
            (folder/'predictions.bbox.json').write_bytes(raw)
            (folder/'done.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
            print(name,passes,len(output),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('--stem',default='e')
    parser.add_argument('--prefix',default='box')
    run(**vars(parser.parse_args()))
