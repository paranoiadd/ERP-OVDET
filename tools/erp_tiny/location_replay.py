"""Recalibrate fixed candidate sets with an ERP training prior, without adding boxes."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from fusion import ROOT, read
from gate import EXPERIMENT
from location import Location, MODES, observations, export, OLD_DIGEST


def rerank(rows, sizes, model):
    groups=defaultdict(list)
    for r in rows:
        groups[r['image_id']].append(r)
    result=[]
    for i,boxes in groups.items():
        if len(boxes)>100:
            raise ValueError('fixed proposal budget')
        arr=np.asarray([[r['category_id'],r['score'],*r['bbox']] for r in boxes],np.float64)
        arr[:,4:]+=arr[:,2:4]
        adjusted=model.adjust(arr,*sizes[i])
        for j in np.argsort(-adjusted[:,1],kind='stable'):
            result.append(dict(boxes[j],score=float(adjusted[j,1])))
    if len(result)!=len(rows):
        raise ValueError('lost detections')
    return result


def run(base,names,prefix='g'):
    tags={('e_cap3','conditional'):'cap3',('e_ctx','conditional'):'ctx',
          ('e_tiles','conditional'):'tiles',('h_tiles','conditional'):'h_tiles'}
    sizes={r['id']:(r['width'],r['height']) for r in
           read(ROOT/'data/four_datasets_merge/releases/v2/annotations/val_full.json')['images']}
    values,classes,train=observations()
    prior,identity=export(base/'location.json')
    models={m:Location.estimate(values,len(classes),m) for m in MODES if m!='conditional'}
    models['conditional']=prior
    for source in names:
        if not EXPERIMENT.fullmatch(source):
            raise ValueError('unknown source')
        src=base/source
        meta=read(src/'done.json')
        raw=(src/'predictions.bbox.json').read_bytes()
        if sha256(raw).hexdigest()!=meta['predictions_sha256']:
            raise ValueError('unexpected source predictions')
        rows=json.loads(raw)
        for mode in MODES if source=='e_cap3' else ('conditional',):
            key=prefix+'_'+tags.get((source,mode),mode if mode!='conditional' else source)
            if not EXPERIMENT.fullmatch(key):
                raise ValueError('invalid replay name')
            folder=base/key
            job=dict(coarse=source,detail='none',policy='rank',selector='location_'+mode,
                     teacher_sha256=OLD_DIGEST,train_sha256=train,
                     prior_sha256=identity if mode=='conditional' else None,
                     source_sha256=meta['predictions_sha256'],
                     code={n:sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in
                           ('location_replay.py','location.py','context.py','geometry.py')})
            if folder.exists():
                if (folder/'done.json').is_file() and read(folder/'done.json')['job']==job:
                    continue
                raise FileExistsError(folder)
            t=time.perf_counter()
            out=rerank(rows,sizes,models[mode])
            duration=time.perf_counter()-t
            blob=json.dumps(out,separators=(',',':'),allow_nan=False).encode()
            result=dict(job=job,input_sha256=meta['input_sha256'],predictions_sha256=sha256(blob).hexdigest(),
                        full_compute_replay=True,boxes=len(out),merge_cpu_s=duration)
            folder.mkdir()
            (folder/'predictions.bbox.json').write_bytes(blob)
            (folder/'done.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
            print(key,len(out),round(duration,3),flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('base',type=Path)
    cli.add_argument('names',nargs='+')
    cli.add_argument('--prefix',default='g')
    run(**vars(cli.parse_args()))
