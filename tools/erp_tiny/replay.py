"""Replay equal-budget choices from a complete four-view run, without retraining."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np

from fusion import ROOT, read, load_source, nms, merge, coco_rows
from gate import EXPERIMENT
from proposal_audit import unpack
from routing import choose


def grouped(windows,image_ids):
    if windows.ndim!=2 or windows.shape[1]!=8 or not np.isfinite(windows).all():
        raise ValueError('incomplete views')
    if not np.array_equal(windows[:,:3],windows[:,:3].astype(np.int64)):
        raise ValueError('malformed IDs')
    if not set(windows[:,0]).issubset(image_ids) or not set(windows[:,1]).issubset({0,1,2,3}):
        raise ValueError('unknown view')
    by_id=defaultdict(list)
    for n,row in enumerate(windows):
        by_id[int(row[0])].append(n)
    return {k:windows[v,1:].astype(np.float64) for k,v in by_id.items()}


def replay(base,name,main,detail,policy,mode):
    if not all(EXPERIMENT.fullmatch(k) for k in (name,main,detail)):
        raise ValueError('run identifier')
    info=read(base/main/'done.json')
    hi=read(base/detail/'done.json')
    if hi['job']['profile']!='belt3' or info['job']['profile']!='native':
        raise ValueError('use one canonical pass and a four-view belt3 pass')
    if info['input_sha256']!=hi['input_sha256']:
        raise ValueError('use one fixed detector')
    images=read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    ids={im['id'] for im in images}
    if len(ids)!=1228 or hi['windows']!=4*len(ids):
        raise ValueError('missing view records')
    coarse,h1=load_source(base,main,images)
    filename=base/detail/'windows.npz'
    wid=sha256(filename.read_bytes()).hexdigest()
    if hi.get('windows_sha256',wid)!=wid:
        raise ValueError('window checksum')
    with np.load(filename,allow_pickle=False) as z:
        windows=grouped(z['rows'],ids)
    prop={}
    if mode=='rpn':
        prop=unpack(base/main/'proposals.npz',info['proposals_sha256'])
        if set(prop)!=ids:
            raise ValueError('incomplete proposal set')
    settings=dict(coarse=main,detail=detail,policy=policy,selector=mode,
                  coarse_sha256=h1,windows_sha256=wid,proposals_sha256=info.get('proposals_sha256'),
                  code={f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                        for f in ('replay.py','routing.py','geometry.py','fusion.py')})
    folder=base/name
    if folder.exists():
        if (folder/'done.json').is_file() and read(folder/'done.json')['job']==settings:
            return
        raise FileExistsError(folder)
    start=time.perf_counter()
    rows=[]
    counts=Counter()
    choices={}
    for im in images:
        k,w,h=im['id'],im['width'],im['height']
        g=coarse.get(k,np.empty((0,6)))
        pair=choose(k,w,h,g,prop.get(k),mode)
        counts[pair]+=1
        choices[k]=pair
        source=windows.get(k,np.empty((0,7)))
        fine=nms(source[np.isin(source[:,0],pair),1:])
        rows.extend(coco_rows(k,merge(g,fine,w,h,policy)))
    elapsed=time.perf_counter()-start
    raw=json.dumps(rows,separators=(',',':'),allow_nan=False).encode()
    result=dict(job=settings,input_sha256=info['input_sha256'],predictions_sha256=sha256(raw).hexdigest(),
                boxes=len(rows),merge_cpu_s=elapsed,full_compute_replay=True,windows_per_image=len(pair),
                choices_by_pair={str(k):v for k,v in sorted(counts.items())})
    folder.mkdir()
    (folder/'predictions.bbox.json').write_bytes(raw)
    (folder/'choices.json').write_text(json.dumps(choices,sort_keys=True)+'\n',encoding='utf8')
    (folder/'done.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(name,len(rows),len(choices),result['choices_by_pair'],round(elapsed,1),'s')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('base',type=Path)
    cli.add_argument('name')
    cli.add_argument('main')
    cli.add_argument('detail')
    cli.add_argument('policy',choices=('union','tiny','support','detail','soft'))
    cli.add_argument('mode',choices=('all','fixed','rpn','detections'))
    replay(**vars(cli.parse_args()))
