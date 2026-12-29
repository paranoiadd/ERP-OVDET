"""Deployment of the self-only edge correction. Python standard library, no GT or training imports."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite, log2
from pathlib import Path


MODEL = 'b3cd08d6772a35e32cefc79926420d8958cc38eb46987ae131d59e4611e52961'
SOURCES = ('student','teacher')


def load(path):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest()!=MODEL:
        raise ValueError('the edge table does not match this experiment')
    model = json.loads(data)
    return set(model['novel']),{k:model['models'][k]['self']['edges'] for k in SOURCES}


def unit(x):
    return max(0.,min(1.,x))


def correct(box,probability,width,height,weights,mode='both'):
    """Single COCO xywh in native resolution. Probability is prior to any cross-model fusion."""
    x,y,a,b = box
    if (min(width,height,a,b)<=0 or not 0.<=probability<=1. or
            not all(map(isfinite,(*box,width,height))) or mode not in ('both','center','extent')):
        raise ValueError('invalid detection or input size')
    ratio = min(1333./width,800./height)
    short = min(a*int(width*ratio+.5)/width,b*int(height*ratio+.5)/height)
    z = min(5.,max(-5.,log2(short/32.)))
    shape = min(5.,max(-5.,log2(a/b)))
    features = [1.,z,shape,probability,unit((48.-short)/32.),probability*z,
                unit(1.-x/a),unit(1.-y/b),unit(1.-(width-x-a)/a),unit(1.-(height-y-b)/b)]
    delta = [max(-.125,min(.125,sum(c*f for c,f in zip(coef,features)))) for coef in weights]
    if mode!='both':
        for i in (0,1):
            shift = (delta[i]+delta[i+2])*.5
            if mode=='center':
                delta[i]=delta[i+2]=shift
            else:
                delta[i]-=shift
                delta[i+2]-=shift
    left,top = max(0.,x+delta[0]*a),max(0.,y+delta[1]*b)
    right,bottom = min(width,x+a+delta[2]*a),min(height,y+b+delta[3]*b)
    if right<=left or bottom<=top:
        raise ValueError('prediction outside the input image')
    return [left,top,right-left,bottom-top]


def group(sources,novel):
    grouped = defaultdict(list)
    for name,records in sources.items():
        if name not in SOURCES:
            raise ValueError('detector must be student or teacher')
        for obj in records:
            if obj['category_id'] in novel:
                grouped[obj['image_id'],obj['category_id']].append((name,obj))
    return grouped


def infer(images,rows,model,*,sources=None,origin='student',mode='both',transfer=None):
    """Adjust only Novel boxes, preserving image IDs, order, labels, count and confidence.

    Use sources for an already fused or visually reranked endpoint. Otherwise the
    rows themselves must be single-model detections. Pass transfer only to study
    applying one detector's calibration coefficients to another detector.
    """
    if origin not in SOURCES or transfer not in (None,*SOURCES):
        raise ValueError('unknown model')
    novel,weights = model
    sizes = {im['id']:(im['width'],im['height']) for im in images}
    if len(sizes)!=len(images) or any(v>100 for v in Counter(r['image_id'] for r in rows).values()):
        raise ValueError('duplicate image or output count exceeds 100')
    inputs = None if sources is None else group(sources,novel)
    out = []
    for obj in rows:
        i,c,box = obj['image_id'],obj['category_id'],obj['bbox']
        if (i not in sizes or len(box)!=4 or c not in range(1,72) or not 0<=obj['score']<=1.
                or not all(map(isfinite,box)) or min(box[2:])<=0):
            raise ValueError('expected standard COCO outputs with category IDs 1..71')
        if c not in novel:
            out.append(obj.copy())
            continue
        name,row = origin,obj
        if inputs is not None:
            matches = [(kind,r) for kind,r in inputs[i,c] if all(abs(u-v)<=1.e-7
                       for u,v in zip(box,r['bbox']))]
            if len(matches)!=1:
                raise ValueError('each fused box must have exactly one unchanged input')
            name,row = matches[0]
        revised = correct(box,row['score'],*sizes[i],weights[transfer or name],mode)
        out.append(dict(obj,bbox=revised))
    return out


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--table',type=Path,required=True)
    cli.add_argument('--images',type=Path,required=True,help='JSON list of id,width,height or COCO image index')
    cli.add_argument('--predictions',type=Path,required=True)
    cli.add_argument('--origin',choices=SOURCES,default='student')
    cli.add_argument('--student',type=Path,help='unmodified student predictions before fusion or CLIP')
    cli.add_argument('--teacher',type=Path,help='unmodified teacher predictions before fusion or CLIP')
    cli.add_argument('--mode',choices=('both','center','extent'),default='both')
    cli.add_argument('--transfer',choices=SOURCES,help='force one coefficient set for diagnostic transfer')
    cli.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    images = json.loads(args.images.read_bytes())
    if isinstance(images,dict):
        images = images['images']
    inputs = {name:json.loads(getattr(args,name).read_bytes()) for name in SOURCES if getattr(args,name)}
    before = json.loads(args.predictions.read_bytes())
    after = infer(images,before,load(args.table),sources=inputs or None,origin=args.origin,
                  mode=args.mode,transfer=args.transfer)
    result = json.dumps(after,separators=(',',':'),allow_nan=False).encode()
    with args.output.open('xb') as f:
        f.write(result)
    print(len(after),'boxes, SHA256',sha256(result).hexdigest())


if __name__=='__main__':
    main()
