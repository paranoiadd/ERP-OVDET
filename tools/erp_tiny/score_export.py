"""Reproduce the student head's float32 score serialization on unmodified source boxes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

try:
    from .audit import check, read, save
except ImportError:
    from audit import check, read, save


def quantize(rows):
    return [dict(r,score=float(np.float32(r['score']))) for r in rows]


def export(base,key):
    f=base/key
    blob=(f/'predictions.bbox.json').read_bytes()
    meta=read(f/'done.json')
    digest=sha256(blob).hexdigest()
    check(digest==meta['predictions_sha256'] and meta['job']['selector'].startswith('stability_'),
          'expected a frozen stability replay')
    rows=quantize(json.loads(blob))
    payload=json.dumps(rows,separators=(',',':'),allow_nan=False).encode()
    folder=base/(key+'_fp32')
    job=dict(meta['job'],description=key+' 保持坐标和顺序，只按模型输出精度写出分数',
             original_sha256=digest,score_dtype='float32',serializer_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    result=dict(job=job,input_sha256=meta['input_sha256'],predictions_sha256=sha256(payload).hexdigest(),
                boxes=len(rows),forward_count=meta['forward_count'],full_compute_replay=True)
    if folder.exists():
        check(read(folder/'done.json')==result and (folder/'predictions.bbox.json').read_bytes()==payload,
              'different FP32 replay already exists')
    else:
        folder.mkdir()
        save(folder/'predictions.bbox.json',payload)
        save(folder/'done.json',result)
    print(folder.name,len(rows),'boxes',result['predictions_sha256'])


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('keys',nargs='+',choices=('u_binary','u_overlap','u_visible'))
    args=parser.parse_args()
    for key in args.keys:
        export(args.base,key)
