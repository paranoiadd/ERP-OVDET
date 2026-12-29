"""Re-rank Novel boxes using only already-kept detections, without raw proposals or GT."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

try:
    from .scale_complement import validate
    from .view_evidence import POLICY, rerank_image
except ImportError:
    from scale_complement import validate
    from view_evidence import POLICY, rerank_image


MODES = ('evidence','identity','permuted','protected','positive','negative','native')


def unit_view(det,w,h):
    # Per-view rows are already post-NMS. Give every row the same prior weight.
    d = np.asarray(det,dtype=np.float32)
    if d.size==0:
        d = d.reshape(0,6)
    validate(d,w,h)
    if len(d)>100 or np.any((d[:,0]<1)|(d[:,0]>71)):
        raise ValueError('expect at most 100 class-1-to-71 detections per view')
    rpn = np.zeros_like(d)
    rpn[:,1] = 1.
    return dict(decoded=d,rpn=rpn)


def revised(rows,native,details,width,height,novel,frame,modes=('evidence',)):
    """Single panorama. Detail arrays are [category,score,x1,y1,x2,y2] in ERP pixels."""
    if not modes or set(modes)-set(MODES):
        raise ValueError('unknown retained-view mode')
    geometry = POLICY.specs(width,height)
    if len(geometry)!=len(details) or any(r['image_id']!=frame for r in native):
        raise ValueError('expected native and each detail view for the same image')
    raw = np.array([[r['category_id'],r['score'],*r['bbox']]for r in native],float).reshape(-1,6)
    raw[:,4:] += raw[:,2:4]
    views = [(unit_view(raw,width,height),None)]
    views.extend((unit_view(a,width,height),spec)for a,spec in zip(details,geometry))
    return dict(rerank_image(rows,views,width,height,novel,frame,modes))


def predict(images,novel,rows,native,windows,modes=('evidence',)):
    dims = {im['id']:(im['width'],im['height'])for im in images}
    if len(dims)!=len(images) or not images or min(min(pair) for pair in dims.values())<=0:
        raise ValueError('invalid panorama index')
    if len(set(novel))!=18 or not set(novel)<=set(range(1,72)):
        raise ValueError('ERP-v2 novel vocabulary required')
    if windows.ndim!=2 or windows.shape[1]!=8 or not np.isfinite(windows).all() or (
            windows[:,:3]!=np.floor(windows[:,:3])).any():
        raise ValueError('invalid windows table')
    by_image = defaultdict(list)
    slots = defaultdict(list)
    cached = defaultdict(list)
    counts = {i:len(POLICY.specs(*wh)) for i,wh in dims.items()}
    for rec in native:
        by_image[rec['image_id']].append(rec)
    for j,rec in enumerate(rows):
        slots[rec['image_id']].append(j)
    if set(by_image)-set(dims) or set(slots)-set(dims):
        raise ValueError('unknown panorama')
    for record in windows:
        i,k = int(record[0]),int(record[1])
        if i not in counts or k<0 or k>=counts[i]:
            raise ValueError('unknown panorama or view')
        cached[i,k].append(record[2:])
    output = {k:list(rows)for k in modes}
    for i,(w,h) in dims.items():
        original = [rows[j]for j in slots[i]]
        detail = [cached[i,k]for k in range(counts[i])]
        revised_rows = revised(original,by_image[i],detail,w,h,set(novel),i,modes)
        for name,items in revised_rows.items():
            for j,r in zip(slots[i],items):
                output[name][j] = r
    return output


def main():
    cli = ArgumentParser(description=__doc__)
    for k in ('images','classes','predictions','native','windows','output'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--mode',choices=MODES,default='evidence')
    args = cli.parse_args()
    images,classes,rows,native = [json.loads(p.read_bytes())for p in
                                  (args.images,args.classes,args.predictions,args.native)]
    with np.load(args.windows,allow_pickle=False)as f:
        output = predict(images,classes['novel'],rows,native,f['rows'],(args.mode,))[args.mode]
    raw = json.dumps(output,separators=(',',':'),allow_nan=False).encode()
    with args.output.open('xb')as stream:
        stream.write(raw)
    print(len(output),'detections',sha256(raw).hexdigest())


if __name__=='__main__':
    main()
