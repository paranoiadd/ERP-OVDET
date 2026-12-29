"""Serialize frozen, refined corners with the live detector's FP32 XYXY convention."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

try:
    from .audit import check, read, save
except ImportError:
    from audit import check, read, save


KEYS = tuple('box_'+name+'_flat' for name in ('orig','dense','focus'))


def corners(rows):
    out = []
    for r in rows:
        x,y,w,h = r['bbox']
        x,y,u,v = map(float,np.asarray([x,y,x+w,y+h],dtype=np.float32))
        check(np.isfinite([x,y,u,v]).all() and u>x and v>y, 'invalid FP32 box')
        # Only coordinates change. The previous replay already stored the device scores.
        check(r['score']==float(np.float32(r['score'])), 'expected previously cast scores')
        out.append(dict(r,bbox=[x,y,u-x,v-y]))
    return out


def export(root, key):
    folder = root/key
    meta = read(folder/'done.json')
    blob = (folder/'predictions.bbox.json').read_bytes()
    digest = sha256(blob).hexdigest()
    check(key in KEYS and meta['job']['selector']=='box_flat' and meta['predictions_sha256']==digest
          and meta['job']['calibration_sha256']==sha256((root/'box_models.json').read_bytes()).hexdigest(),
          'unverified frozen model or input')
    raw = corners(json.loads(blob))
    payload = json.dumps(raw,separators=(',',':'),allow_nan=False).encode()
    item = dict(job=dict(meta['job'],original_sha256=digest,coordinate_dtype='float32_xyxy',
                         selector='box_flat_fp32',serializer_sha256=sha256(Path(__file__).read_bytes()).hexdigest()),
                input_sha256=meta['input_sha256'],predictions_sha256=sha256(payload).hexdigest(),
                boxes=len(raw),forward_count=meta['forward_count'],full_compute_replay=True)
    dest = root/(key+'_fp32')
    if dest.exists():
        check(read(dest/'done.json')==item and (dest/'predictions.bbox.json').read_bytes()==payload,
              'inconsistent FP32 export')
    else:
        dest.mkdir()
        save(dest/'predictions.bbox.json',payload)
        save(dest/'done.json',item)
    print(dest.name,len(raw),item['predictions_sha256'])


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('keys',nargs='+',choices=KEYS)
    args=cli.parse_args()
    for key in args.keys:
        export(args.root,key)
