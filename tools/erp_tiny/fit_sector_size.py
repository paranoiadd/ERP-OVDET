"""Fit a scale-specific teacher presence prior and a within-class size permutation."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .fit_sector_prior import PENALTY, TEACHER, data, evaluate, fit
    from .geometry import canonical_short
    from .sector_prior import QUERIES, nearby
    from .sector_size import MODES, load_scale
except ImportError:
    from fit_sector_prior import PENALTY, TEACHER, data, evaluate, fit
    from geometry import canonical_short
    from sector_prior import QUERIES, nearby
    from sector_size import MODES, load_scale


def targets(bank, novel):
    ims = {im['id']:(i,im['width'],im['height']) for i,im in enumerate(bank['images'])}
    groups = defaultdict(list)
    for row in bank['annotations']:
        cat = row['category_id']
        if cat not in novel or row['score']<(.18 if len(set(row['views']))>=2 else .35):
            continue
        i,w,h = ims[row['image_id']]
        x,y,bw,bh = row['bbox']
        side = canonical_short([[x,y,x+bw,y+bh]],w,h)[0]
        visible = nearby(QUERIES,[(x+.5*bw)/w],w==2*h)[:,0]
        groups[novel.index(cat)].append((i,visible,side<32.))
    return groups,len(ims)


def occupancy(groups,n,m,shuffle=False,seed=3407,held=None):
    out = np.zeros((n,len(QUERIES),m))
    rng = np.random.default_rng(seed)
    for cat, entries in sorted(groups.items()):
        selected = np.array([small for _,_,small in entries])
        if shuffle:
            # A held-out scene never donates a scale label to a fitting scene.
            folds = np.array([bool(held[i]) if held is not None else False for i,_,_ in entries])
            for fold in (False,True):
                in_fold = folds==fold
                selected[in_fold] = rng.permutation(selected[in_fold])
        for (i,visible,_),keep in zip(entries,selected):
            if keep:
                out[i,visible,cat] = 1.
    return out


def run(root):
    x,y,held,novel,_ = data(root)
    raw = (root/'teacher/teacher.json').read_bytes()
    if sha256(raw).hexdigest()!=TEACHER:
        raise ValueError('training data changed')
    known = (root/'sector_prior.json').read_bytes()
    groups,n = targets(json.loads(raw),novel)
    small = occupancy(groups,n,len(novel))
    if small.shape!=y.shape or np.any(small>y):
        raise ValueError('different labels from the general calibration')
    doc = dict(side=32,general_sha256=sha256(known).hexdigest(),teacher_sha256=TEACHER,
               penalty=PENALTY,images=n,held_images=int(held.sum()),small_positives=int(small.sum()),
               code={p:sha256(Path(__file__).with_name(p).read_bytes()).hexdigest() for p in
                     ('fit_sector_size.py','sector_size.py','sector_prior.py','fit_sector_prior.py')},
               models={})
    for mode in ('size_global','size_sector','size_shuffle'):
        method = 'global' if mode=='size_global' else 'sector'
        shuffled = mode=='size_shuffle'
        labels = occupancy(groups,n,len(novel),True,held=held) if shuffled else small
        params = fit(x[~held],labels[~held],method)
        report = evaluate(x[held],small[held],params)
        w,b,baseline = fit(x,occupancy(groups,n,len(novel),True) if shuffled else small,method)
        doc['models'][mode] = dict(coef=w.tolist(),offset=(b-baseline).tolist(),holdout=report)
        print(mode,report,flush=True)
    if np.array_equal(doc['models']['size_sector']['coef'],doc['models']['size_shuffle']['coef']):
        raise ValueError('the size permutation did not produce an independent control')
    path = root/'sector_size.json'
    output = (json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if path.exists():
        if output!=path.read_bytes():
            raise ValueError('a different scale prior already exists')
    else:
        with path.open('xb') as f:
            f.write(output)
    for mode in MODES:
        _,digest = load_scale(path,mode,sha256(output).hexdigest())
    print('frozen',digest)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
