"""Portable, annotation-free scene calibration. No path, domain tag or GT is used for routing."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import exp, fsum, isfinite
from pathlib import Path

try:
    from .edge_infer import SOURCES, correct, group
except ImportError:
    from edge_infer import SOURCES, correct, group


TABLE = 'a3575d56956ca2acc693371ef86b77b7c06ab4112cf666b9f3eee241cf685939'
POLICIES = ('soft_transfer','projected_transfer','soft','projected','pooled','transfer')


def load(path):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest()!=TABLE:
        raise ValueError('unrecognized calibration table')
    return json.loads(raw)


def cue(rows,base,threshold):
    """Max-presence vector of the 50 training classes. Keep label order fixed."""
    seen = {}
    for row in rows:
        c = row['category_id']
        p = row['score']
        if not 0.<=p<=1. or c not in range(1,72):
            raise ValueError('invalid source detection')
        if p>=threshold:
            seen[c] = max(seen.get(c,0.),p)
    return [seen.get(c,0.) for c in base]


def route(rows,model,origin,policy):
    if origin not in SOURCES or policy not in POLICIES:
        raise ValueError('unavailable detector or scene policy')
    # Coefficients learned from teacher predictions are just a table.
    # The gate always reads detections from the actual model used on this image.
    reg = model['models']['teacher' if policy.endswith('transfer') else origin]
    if policy in ('pooled','transfer'):
        return reg['pooled']
    features = [1.,*cue(rows,model['base'],model['params']['cue_floor'])]
    classifier = model['models'][origin]['classifier']
    logits = [fsum(v*t for v,t in zip(features,col)) for col in zip(*classifier)]
    prob = [exp(t-max(logits)) for t in logits]
    p = {k:q/fsum(prob) for k,q in zip(model['domains'],prob)}
    if policy.startswith('projected'):
        weight = p['indoor']+p['pandora']
        return [[weight*v for v in coeff] for coeff in reg['pooled']]
    return [[fsum(p[k]*reg['known'][k][i][j] for k in model['domains']) for j in range(10)]
            for i in range(4)]


def infer(images,rows,model,*,sources=None,origin='student',policy='soft_transfer'):
    """COCO boxes in original pixels. Pass raw parents only for fused or visually reranked inputs."""
    sizes = {im['id']:(im['width'],im['height']) for im in images}
    if (len(sizes)!=len(images) or origin not in SOURCES or policy not in POLICIES or
            any(n>100 for n in Counter(r['image_id'] for r in rows).values())):
        raise ValueError('duplicate sizes, invalid option or over-budget detections')
    if sources is not None and (not sources or not set(sources)<=set(SOURCES)):
        raise ValueError('invalid detector provenance')
    novel = set(model['novel'])
    parents = {origin:rows} if sources is None else sources
    by_image = defaultdict(list)
    for k,preds in parents.items():
        for r in preds:
            by_image[k,r['image_id']].append(r)
    lookup = None if sources is None else group(sources,novel)
    cache,out = {},[]
    for obj in rows:
        i,c,box = obj['image_id'],obj['category_id'],obj['bbox']
        if (i not in sizes or c not in range(1,72) or not 0.<=obj['score']<=1.
                or len(box)!=4 or not all(map(isfinite,box)) or min(box[2:])<=0):
            raise ValueError('expected original-pixel COCO detections with IDs 1..71')
        if c not in novel:
            out.append(obj.copy())
            continue
        name,row = origin,obj
        if lookup is not None:
            matches = [(k,r) for k,r in lookup[i,c] if all(abs(x-y)<=1.e-7 for x,y in zip(box,r['bbox']))]
            if len(matches)!=1:
                raise ValueError('fused Novel box has no unique original detection')
            name,row = matches[0]
        if (name,i) not in cache:
            cache[name,i] = route(by_image[name,i],model,name,policy)
        revised = correct(box,row['score'],*sizes[i],cache[name,i])
        out.append(dict(obj,bbox=revised))
    return out


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--images',type=Path,required=True,help='JSON list of id,width,height or COCO image index')
    cli.add_argument('--predictions',type=Path,required=True)
    cli.add_argument('--table',type=Path,required=True)
    cli.add_argument('--origin',choices=SOURCES,default='student')
    cli.add_argument('--policy',choices=POLICIES,default='soft_transfer')
    cli.add_argument('--student',type=Path,help='pre-fusion or pre-CLIP student scores and boxes')
    cli.add_argument('--teacher',type=Path,help='pre-fusion or pre-CLIP teacher scores and boxes')
    cli.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    images = json.loads(args.images.read_bytes())
    if isinstance(images,dict):
        images = images['images']
    parents = {k:json.loads(getattr(args,k).read_bytes()) for k in SOURCES if getattr(args,k)}
    rows = json.loads(args.predictions.read_bytes())
    result = infer(images,rows,load(args.table),sources=parents or None,origin=args.origin,policy=args.policy)
    raw = json.dumps(result,allow_nan=False,separators=(',',':')).encode()
    with args.output.open('xb') as f:
        f.write(raw)
    print(len(rows),'predictions',sha256(raw).hexdigest())


if __name__=='__main__':
    main()
