"""Re-rank paired Novel detections using a student's pre-NMS views. NumPy only."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

try:
    from .nested import PROFILES
    from .scale_complement import validate
    from .view_reserve import PARAMS, select, support
except ImportError:
    from nested import PROFILES
    from scale_complement import validate
    from view_reserve import PARAMS, select, support


POLICY = PROFILES['combo_nested_budget_band_joint']
VARIANTS = ('identity','evidence','permuted','positive','negative','uniform','kept','native','protected')


def indexed(batch, name, count):
    """Load the original observation format, retaining row alignment."""
    rows = batch[name]
    offsets = batch[name+'_offsets']
    cap = 100 if name=='kept' else 1000
    if (rows.ndim!=2 or rows.shape[1]!=6 or offsets.shape!=(count+1,) or
            not np.issubdtype(offsets.dtype,np.integer) or offsets[0]!=0 or offsets[-1]!=len(rows) or
            (np.diff(offsets)<0).any() or (np.diff(offsets)>cap).any() or not np.isfinite(rows).all()
            or (rows[:,4]<0).any() or (rows[:,4]>1).any()):
        raise ValueError('invalid stage rows')
    labels = rows[:,5]
    if name=='rpn':
        if np.any(labels!=0):
            raise ValueError('unexpected RPN category')
    elif np.any((labels!=np.floor(labels))|(labels<1)|(labels>71)):
        raise ValueError('expected foreground category IDs 1 through 71')
    return offsets,rows


def views_by_image(batch, images, include_kept=False):
    """Read only the RPN and decoded arrays for the default method."""
    views = batch['views']
    if views.ndim!=2 or views.shape[1]!=5 or not np.issubdtype(views.dtype,np.integer):
        raise ValueError('invalid view index')
    entries = [indexed(batch,n,len(views)) for n in (('rpn','decoded','kept') if include_kept
                                                    else ('rpn','decoded'))]
    if not np.array_equal(entries[0][0],entries[1][0]):
        raise ValueError('unpaired proposal and RoI rows')
    seen = set()
    pos = 0
    while pos<len(views):
        i = int(views[pos,0])
        if i not in images or i in seen:
            raise ValueError('unknown or repeated panorama')
        seen.add(i)
        w,h = images[i]
        packed = []
        for spec in (None,*POLICY.specs(w,h)):
            shape = (-1,0,0,0) if spec is None else tuple(spec.geometry)
            if pos>=len(views) or tuple(views[pos])!=(i,*shape):
                raise ValueError('wrong crop order or panorama geometry')
            data = {name:rows[ix[pos]:ix[pos+1]][:,[5,4,0,1,2,3]] for name,(ix,rows) in
                    zip(('rpn','decoded','kept'),entries)}
            packed.append((data,spec))
            pos += 1
        yield i,packed
    if seen!=set(images):
        raise ValueError('missing panoramas')


def signals(head,views,w,h,modes,frame):
    """Counterfactuals leave the input detection set and confidence budget fixed."""
    if set(modes)-set(VARIANTS) or len(modes)!=len(set(modes)):
        raise ValueError('unexpected support control')
    if len(views)!=len(POLICY.specs(w,h))+1 or views[0][1] is not None:
        raise ValueError('wrong number of views')
    full = support(head,views,w,h)
    for mode in modes:
        if mode=='identity':
            yield mode,np.zeros(len(head))
        elif mode=='evidence':
            yield mode,full
        elif mode=='protected':
            # Taper the update to zero at the existing 0.5 high-confidence boundary.
            yield mode,full*np.clip(1.-2.*head[:,1],0.,1.)
        elif mode=='positive':
            yield mode,np.maximum(full,0.)
        elif mode=='negative':
            yield mode,np.minimum(full,0.)
        elif mode=='permuted':
            yield mode,np.random.default_rng(PARAMS['shuffle_seed']+int(frame)).permutation(full)
        elif mode=='native':
            yield mode,support(head,views[:1],w,h)
        else:
            alternatives = []
            for data,spec in views:
                decoded = data['decoded' if mode=='uniform' else 'kept']
                unit = np.zeros_like(decoded)
                unit[:,1] = 1.
                alternatives.append((dict(rpn=unit,decoded=decoded),spec))
            yield mode,support(head,alternatives,w,h)


def rerank_image(rows, views, width, height, novel, frame, modes=('evidence',)):
    """The original input order, coordinates, class IDs and all Base scores are retained."""
    if (len(rows)>100 or any(r['image_id']!=frame or not 1<=r['category_id']<=71 or
                             not 0<=r['score']<=1 for r in rows)):
        raise ValueError('one panorama with at most 100 detections required')
    idx = [j for j,r in enumerate(rows)if r['category_id'] in novel]
    head = np.array([[rows[j]['category_id'],rows[j]['score'],*rows[j]['bbox']] for j in idx],
                    dtype=float).reshape(-1,6)
    head[:,4:] += head[:,2:4]
    validate(head,width,height)
    for mode,response in signals(head,views,width,height,modes,frame):
        out = list(rows)
        if mode!='identity':
            revised,_ = select(head,len(head),response,'evidence',frame)
            for j,p in zip(idx,revised[:,1]):
                if rows[j]['score']!=p:
                    out[j] = dict(rows[j],score=float(p))
        yield mode,out


def predict(images,novel,rows,stage_file,modes=('evidence',)):
    dims = {r['id']:(r['width'],r['height']) for r in images}
    if (len(dims)!=len(images) or not images or min(min(s) for s in dims.values())<=0 or
            len(set(novel))!=18 or not set(novel)<=set(range(1,72))):
        raise ValueError('ERP-v2 image index and target vocabulary required')
    order = defaultdict(list)
    for j,r in enumerate(rows):
        if r['image_id'] not in dims:
            raise ValueError('detection for an unknown image')
        order[r['image_id']].append(j)
    out = {mode:list(rows) for mode in modes}
    with np.load(stage_file,allow_pickle=False) as z:
        for i,views in views_by_image(z,dims,'kept' in modes):
            selected = [rows[j] for j in order[i]]
            for mode,result in rerank_image(selected,views,*dims[i],set(novel),i,modes):
                for j,r in zip(order[i],result):
                    out[mode][j] = r
    return out


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('images','classes','predictions','stages','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--mode',choices=VARIANTS,default='evidence')
    cli.add_argument('--stages-sha256')
    a = cli.parse_args()
    if a.stages_sha256 and sha256(a.stages.read_bytes()).hexdigest()!=a.stages_sha256:
        cli.error('wrong observation cache')
    images,classes,rows = [json.loads(p.read_bytes()) for p in (a.images,a.classes,a.predictions)]
    result = predict(images,classes['novel'],rows,a.stages,(a.mode,))[a.mode]
    raw = json.dumps(result,separators=(',',':'),allow_nan=False).encode()
    with a.output.open('xb') as f:
        f.write(raw)
    print(len(result),'detections',sha256(raw).hexdigest())


if __name__=='__main__':
    main()
