"""Evaluate Base-predicted detail demand, including two equal-budget permutation checks."""
from argparse import ArgumentParser
from collections import defaultdict, Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from fusion import ROOT, by_image, read
from gate import EXPERIMENT
from scene import export, TRAIN_SHA
from size_policy import choose_size


def shuffled(indices,choices,groups,seed):
    result=dict(choices)
    buckets=defaultdict(list)
    for k in indices:
        buckets[groups[k]].append(k)
    rng=np.random.default_rng(seed)
    for items in buckets.values():
        before=[choices[i] for i in items]
        for i,flag in zip(items,rng.permutation(before)):
            result[i]=bool(flag)
        if sum(before)!=sum(result[k] for k in items):
            raise RuntimeError('changed forward count')
    return result


def run(base,prefix='q'):
    model,identity=export(base/'scene.json')
    images=read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    main,low,high='n90','v_pair_odds','v_vote'
    ref=read(base/main/'done.json')['input_sha256']
    records,hashes={},{}
    for label in (main,low,high):
        f=base/label
        m=read(f/'done.json')
        raw=(f/'predictions.bbox.json').read_bytes()
        if sha256(raw).hexdigest()!=m['predictions_sha256'] or m['input_sha256']!=ref:
            raise ValueError('changed scores or weights')
        hashes[label]=m['predictions_sha256']
        rows=json.loads(raw)
        if label==main:
            native=by_image(rows)
        else:
            records[label]=defaultdict(list)
            for r in rows:
                records[label][r['image_id']].append(r)
    empty=np.empty((0,6))
    dims={r['id']:(r['width'],r['height']) for r in images}
    scores={i:model.score(native.get(i,empty),w,h) for i,(w,h) in dims.items()}
    choices={i:choose_size(w,h,'triple') for i,(w,h) in dims.items()}
    middle=[k for k in dims if choices[k] in ('large','double')]
    selection={i:scores[i]>0 for i in middle}
    methods={'scene':selection}
    for seed in (3407,3408,3409):
        methods['shuffle_'+str(seed)]=shuffled(middle,selection,dict.fromkeys(middle,0),seed)
        methods['within_'+str(seed)]=shuffled(middle,selection,dims,seed)
    for method,flags in methods.items():
        key=prefix+'_'+method
        if not EXPERIMENT.fullmatch(key):
            raise ValueError('experiment name')
        folder=base/key
        job=dict(coarse=main,detail=low+'+'+high,policy='scene',selector=method,hashes=hashes,
                 train_sha256=TRAIN_SHA,table_sha256=identity,
                 code={k:sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
                       for k in ('scene.py','scene_replay.py','geometry.py','size_policy.py')})
        if folder.exists():
            if (folder/'done.json').exists() and read(folder/'done.json')['job']==job:
                continue
            raise FileExistsError(key)
        start=time.perf_counter()
        out,assignment=[],{}
        for i in dims:
            use=flags.get(i,False)
            assignment[i]='adjacent' if use else choices[i]
            out.extend(records[high if use else low][i])
        counts=Counter(assignment.values())
        elapsed=time.perf_counter()-start
        blob=json.dumps(out,separators=(',',':'),allow_nan=False).encode()
        result=dict(job=job,input_sha256=ref,predictions_sha256=sha256(blob).hexdigest(),boxes=len(out),
                    full_compute_replay=True,merge_cpu_s=elapsed,scale_counts=dict(counts),
                    forward_count=2*len(images)-counts['native']+counts['adjacent'])
        folder.mkdir()
        (folder/'predictions.bbox.json').write_bytes(blob)
        (folder/'choices.json').write_text(json.dumps(assignment,sort_keys=True)+'\n',encoding='utf8')
        (folder/'done.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
        print(key,result['forward_count'],dict(counts),Counter(dims[i] for i,v in flags.items() if v),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('--prefix',default='q')
    run(**vars(parser.parse_args()))
