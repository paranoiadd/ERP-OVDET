"""Select at most one second scale according to the decoded image dimensions."""
from collections import Counter
from hashlib import sha256
import json
from math import log
from pathlib import Path
import time
import numpy as np

try:
    from .fusion import ROOT, read, load_source, merge, coco_rows
except ImportError:
    from fusion import ROOT, read, load_source, merge, coco_rows


SIZES={'native':(1333,800),'large':(2000,1200),'double':(2666,1600),'triple':(3999,2400)}


def choose_size(width,height,maximum='double',skip=True):
    if maximum not in ('double','triple') or min(width,height)<=0:
        raise ValueError('image dimensions or scale limit')
    choices=list(SIZES)
    choices=choices[(0 if skip else 1):choices.index(maximum)+1]
    def distortion(key):
        w,h=SIZES[key]
        return abs(log(min(max(w,h)/max(width,height),min(w,h)/min(width,height))))
    return min(choices,key=distortion)


def replay(base,name,main,others,policy,skip):
    images=read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    if not all(s.replace('_','').isalnum() for s in [name,main]+others):
        raise ValueError('run names')
    set_by_scale={}
    hashes={}
    source=None
    for job in [main]+others:
        meta=read(base/job/'done.json')
        if source is None:
            source=meta['input_sha256']
        if meta['input_sha256']!=source:
            raise ValueError('same checkpoint required')
        profile=meta['job']['profile']
        if profile not in SIZES or profile in set_by_scale:
            raise ValueError('unknown or duplicate scale')
        set_by_scale[profile],hashes[job]=load_source(base,job,images)
    if list(set_by_scale)!=list(SIZES)[:len(set_by_scale)] or len(set_by_scale) not in (3,4):
        raise ValueError('provide native, large, double and optional triple in order')
    cap=list(set_by_scale)[-1]
    settings=dict(coarse=main,detail='+'.join(others),policy=policy,selector='resolution_'+cap,
                  skip=skip,hashes=hashes,code={f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                  for f in ('size_policy.py','fusion.py','geometry.py')})
    folder=base/name
    if folder.exists():
        if (folder/'done.json').is_file() and read(folder/'done.json')['job']==settings:
            return
        raise FileExistsError(folder)
    start=time.perf_counter()
    count=Counter()
    rows=[]
    empty=np.empty((0,6))
    for im in images:
        i,w,h=im['id'],im['width'],im['height']
        choice=choose_size(w,h,cap,skip)
        count[choice]+=1
        coarse=set_by_scale['native'].get(i,empty)
        boxes=coarse if choice=='native' else merge(coarse,set_by_scale[choice].get(i,empty),w,h,policy)
        rows.extend(coco_rows(i,boxes))
    elapsed=time.perf_counter()-start
    raw=json.dumps(rows,separators=(',',':'),allow_nan=False).encode()
    result=dict(job=settings,input_sha256=source,predictions_sha256=sha256(raw).hexdigest(),
                boxes=len(rows),scale_counts=dict(count),forward_count=len(images)*2-count['native'],
                merge_cpu_s=elapsed,full_compute_replay=True)
    folder.mkdir()
    (folder/'predictions.bbox.json').write_bytes(raw)
    (folder/'done.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(name,len(rows),dict(count),result['forward_count'])


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('base',type=Path)
    cli.add_argument('name')
    cli.add_argument('main')
    cli.add_argument('others',nargs='+')
    cli.add_argument('--policy',choices=['union','tiny','support'],default='support')
    cli.add_argument('--skip',action='store_true')
    replay(**vars(cli.parse_args()))
