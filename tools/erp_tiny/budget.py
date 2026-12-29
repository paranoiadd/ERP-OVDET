"""Shuffle the same second-pass scales across images to test the routing decision."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np

from fusion import ROOT, read, load_source, merge, coco_rows
from gate import EXPERIMENT
from size_policy import choose_size


def assignments(images,seed,maximum='triple'):
    keys=sorted(images,key=lambda r:r['id'])
    selected=[choose_size(im['width'],im['height'],maximum) for im in keys]
    shuffled=np.random.default_rng(seed).permutation(selected).tolist()
    if Counter(selected)!=Counter(shuffled):
        raise ValueError('inconsistent scale budget')
    return {im['id']:k for im,k in zip(keys,shuffled)}


def reassign(base,prefix,sources,seeds):
    if not all(EXPERIMENT.fullmatch(k) for k in sources+[prefix]):
        raise ValueError('invalid run name')
    images=read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    data={}
    hashes={}
    checkpoint=None
    for key in sources:
        meta=read(base/key/'done.json')
        if checkpoint is None:
            checkpoint=meta['input_sha256']
        if checkpoint!=meta['input_sha256']:
            raise ValueError('use identical weights')
        scale=meta['job']['profile']
        data[scale],hashes[key]=load_source(base,key,images)
    if list(data)!=['native','large','double','triple']:
        raise ValueError('order: native large double triple')
    for seed in seeds:
        key=prefix+'_'+str(seed)
        folder=base/key
        assignment=assignments(images,seed)
        settings=dict(coarse=sources[0],detail='+'.join(sources[1:]),policy='support',
                      selector='permutation',hashes=hashes,seed=seed,
                      code={f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                            for f in ('budget.py','size_policy.py','fusion.py','geometry.py')})
        if folder.exists():
            if (folder/'done.json').is_file() and read(folder/'done.json')['job']==settings:
                continue
            raise FileExistsError(folder)
        start=time.perf_counter()
        counts=Counter(assignment.values())
        out=[]
        empty=np.empty((0,6))
        for im in images:
            i=im['id']
            k=assignment[i]
            coarse=data['native'].get(i,empty)
            rows=coarse if k=='native' else merge(coarse,data[k].get(i,empty),im['width'],im['height'],'support')
            out.extend(coco_rows(i,rows))
        elapsed=time.perf_counter()-start
        raw=json.dumps(out,separators=(',',':'),allow_nan=False).encode()
        job=dict(job=settings,input_sha256=checkpoint,predictions_sha256=sha256(raw).hexdigest(),
                 boxes=len(out),forward_count=len(images)*2-counts['native'],scale_counts=dict(counts),
                 merge_cpu_s=elapsed,full_compute_replay=True)
        folder.mkdir()
        (folder/'predictions.bbox.json').write_bytes(raw)
        (folder/'done.json').write_text(json.dumps(job,indent=2)+'\n',encoding='utf8')
        (folder/'choices.json').write_text(json.dumps(assignment,sort_keys=True)+'\n',encoding='utf8')
        print(key,len(out),counts)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('base',type=Path)
    cli.add_argument('prefix')
    cli.add_argument('sources',nargs=4)
    cli.add_argument('--seeds',nargs='+',type=int,default=[3407,3408,3409])
    reassign(**vars(cli.parse_args()))
