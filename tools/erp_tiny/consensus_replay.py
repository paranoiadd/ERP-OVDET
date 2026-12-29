"""Compare scale votes and localization at fixed compute on the same native weights."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from consensus import MODES, branches, refine
from detail_policy import context_odds
from frozen_context import restore
from fusion import ROOT, read, load_source, merge, coco_rows
from gate import EXPERIMENT
from size_policy import choose_size


def run(base,prefix='v'):
    images=read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']
    vocab=read(ROOT/'data/four_datasets_merge/releases/v2/annotations/train_base.json')['categories']
    ctx,digest=restore(base/'context_all.json',[c['name'] for c in vocab])
    data,hashes={},{}
    ref=read(base/'n90/done.json')['input_sha256']
    for key in ('n90','s15','s20','s30'):
        record=read(base/key/'done.json')
        if record['input_sha256']!=ref:
            raise ValueError('different weights')
        data[record['job']['profile']],hashes[key]=load_source(base,key,images)
    empty=np.empty((0,6))
    for mode in (*MODES,'joint_odds','pair_align','pair_odds'):
        name=prefix+'_'+mode
        if not EXPERIMENT.fullmatch(name):
            raise ValueError('unsupported experiment name')
        folder=base/name
        pair=mode.startswith('pair')
        odds=mode.endswith('_odds')
        job=dict(coarse='n90',detail='s15+s20+s30',policy='support',selector='scale_'+mode,
                 context=digest if odds else None,hashes=hashes,
                 code={n:sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                       for n in ('consensus.py','consensus_replay.py','geometry.py','size_policy.py',
                                 'fusion.py','detail_policy.py','frozen_context.py','context.py')})
        if folder.exists():
            if (folder/'done.json').exists() and read(folder/'done.json')['job']==job:
                continue
            raise FileExistsError(name)
        rows,counts=[],Counter()
        start=time.perf_counter()
        for im in images:
            i,w,h=im['id'],im['width'],im['height']
            normal=data['native'].get(i,empty)
            views=branches(w,h)
            if not views:
                output=normal
            else:
                if pair:
                    chosen=choose_size(w,h,'triple')
                    views=(chosen,)
                    normal,extra=refine(normal,data[chosen].get(i,empty),w,h,('native',chosen),'align')
                else:
                    a,b=(data[view].get(i,empty) for view in views)
                    first,second=refine(a,b,w,h,views,mode.split('_')[0])
                    extra=np.concatenate([first,second])
                if odds:
                    extra=context_odds(ctx,normal,extra)
                output=merge(normal,extra,w,h,'support')
            counts.update(views)
            rows.extend(coco_rows(i,output))
        elapsed=time.perf_counter()-start
        blob=json.dumps(rows,separators=(',',':'),allow_nan=False).encode()
        result=dict(job=job,input_sha256=ref,predictions_sha256=sha256(blob).hexdigest(),
                    scale_counts=dict(counts),forward_count=len(images)+sum(counts.values()),
                    full_compute_replay=True,boxes=len(rows),merge_cpu_s=elapsed)
        folder.mkdir()
        (folder/'predictions.bbox.json').write_bytes(blob)
        (folder/'done.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
        print(name,result['forward_count'],len(rows),round(elapsed,2),flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('base',type=Path)
    cli.add_argument('--prefix',default='v')
    run(**vars(cli.parse_args()))
