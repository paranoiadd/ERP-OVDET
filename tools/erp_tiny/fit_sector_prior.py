"""Fit class presence in fixed sectors of training panoramas without validation data."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

try:
    from .base_views import manifest, unpack
    from .context import TRAIN
    from .fit_quality import training_records
    from .quality import REFERENCE
    from .scene import TRAIN_SHA
    from .sector_prior import (CLASSES, LIMIT, MIN_BASE, MODES, QUERIES, RADIUS,
                               STRENGTH, VERSION, cues, load_table, nearby)
except ImportError:
    from base_views import manifest, unpack
    from context import TRAIN
    from fit_quality import training_records
    from quality import REFERENCE
    from scene import TRAIN_SHA
    from sector_prior import (CLASSES, LIMIT, MIN_BASE, MODES, QUERIES, RADIUS,
                              STRENGTH, VERSION, cues, load_table, nearby)


PENALTY = 4.
TEACHER = '0f6fc86ffc66a2e29bfe0f442e60cbdd19d700f4dcd1f614b8422329ae43fd37'
VIEWS = 'c204c84e0304d17b9a2ba22ea69c8f948002484efe58941cce3f304000a8090f'


def data(root):
    held, novel, _ = training_records()
    base = sorted(set(range(1,CLASSES+1))-set(novel))
    bank = (root/'teacher/teacher.json').read_bytes()
    path = root/'base_views/base_views.npz'
    info = json.loads((path.parent/'done.json').read_bytes())
    raw = json.loads(TRAIN.read_bytes())
    if (sha256(bank).hexdigest()!=TEACHER or sha256(path.read_bytes()).hexdigest()!=VIEWS or
            info['views_sha256']!=VIEWS or info['input_sha256']!=REFERENCE or
            info['train_sha256']!=TRAIN_SHA or info['job']['profile']!='base_views'):
        raise ValueError('changed training candidates or detector')
    teacher = json.loads(bank)
    if (teacher['images']!=raw['images'] or teacher['categories']!=raw['categories'] or
            teacher['info']['train_sha256']!=TRAIN_SHA):
        raise ValueError('incompatible pseudo vocabulary')
    labels = defaultdict(list)
    for ann in teacher['annotations']:
        cat = ann['category_id']
        threshold = .18 if len(set(ann['views']))>=2 else .35
        if cat in novel and ann['score']>=threshold:
            left,_,span,_ = ann['bbox']
            labels[ann['image_id']].append((novel.index(cat),left+span/2))
    x, y, test = [],[],[]
    with np.load(path,allow_pickle=False) as view:
        for im, scales, rows in unpack(manifest(),view):
            i,w,h = im['id'],im['width'],im['height']
            if scales[0]!='native':
                raise ValueError('expected native detections first')
            x.append(cues(rows[0],QUERIES,w,h,base))
            presence = np.zeros((len(QUERIES),len(novel)))
            for j,center in labels[i]:
                presence[nearby(QUERIES,[center/w],w==2*h)[:,0],j] = 1.
            y.append(presence)
            test.append(held[i])
    return np.stack(x),np.stack(y),np.array(test,dtype=bool),novel,base


def ablation(x,y,mode,seed=3407):
    """Rotate all target sectors together so class counts and image membership stay fixed."""
    if mode not in MODES or x.shape[:2]!=y.shape[:2] or x.ndim!=3 or y.ndim!=3:
        raise ValueError('invalid directional samples')
    rng = np.random.default_rng(seed)
    if mode=='global':
        x = x.copy()
        x[:,:,x.shape[2]//2:] = 0.
    if mode=='rotate':
        offsets = rng.integers(x.shape[1],size=(len(x),1))
        y = y[np.arange(len(x))[:,None],(np.arange(x.shape[1])+offsets)%x.shape[1]]
    if mode=='shuffle':
        y = y[rng.permutation(len(x))]
    return x,y


def fit(x,y,mode):
    x,y = ablation(x,y,mode)
    n,b,k = x.shape
    m = y.shape[2]
    x = x.reshape(-1,k)
    y = y.reshape(-1,m)
    baseline = logit((y.sum(0)/b+.5)/(n+1.))
    initial = np.zeros((k+1,m))
    initial[-1] = baseline

    def objective(z):
        p = z.reshape(k+1,m)
        w,intercept = p[:-1],p[-1]
        scores = x@w+intercept
        loss = (np.logaddexp(0.,scores)-y*scores).sum()/b
        loss += .5*PENALTY*np.square(w).sum()
        # Symmetric half-observations keep the fit finite on rare categories.
        loss += (np.logaddexp(0.,intercept)-.5*intercept).sum()
        residual = (expit(scores)-y)/b
        grad = np.empty_like(p)
        grad[:-1] = x.T@residual+PENALTY*w
        grad[-1] = residual.sum(0)+expit(intercept)-.5
        return float(loss),grad.ravel()

    result = minimize(objective,initial.ravel(),jac=True,method='L-BFGS-B',
                      options=dict(maxiter=500,ftol=1.e-11))
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(result.message)
    p = result.x.reshape(k+1,m)
    return p[:-1],p[-1],baseline


def evaluate(x,y,p):
    w,b,bias = p
    score = x@w+b
    ll = (np.logaddexp(0.,score)-y*score).mean()
    ref = (np.logaddexp(0.,bias)-y*bias).mean()
    return dict(log_loss=float(ll),constant_log_loss=float(ref),
                brier=float(np.square(expit(score)-y).mean()))


def run(root):
    x,y,held,novel,base = data(root)
    result = dict(version=VERSION,novel=novel,base=base,images=len(x),held_images=int(held.sum()),
                  train_sha256=TRAIN_SHA,reference_sha256=REFERENCE,teacher_sha256=TEACHER,
                  views_sha256=VIEWS,penalty=PENALTY,
                  params=dict(queries=QUERIES.tolist(),radius=RADIUS,min_base=MIN_BASE,
                              strength=STRENGTH,limit=float(LIMIT)),
                  code={name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ('sector_prior.py','fit_sector_prior.py','base_views.py','fit_quality.py')},
                  models={})
    for mode in MODES:
        test = evaluate(x[held],y[held],fit(x[~held],y[~held],mode))
        w,b,baseline = fit(x,y,mode)
        result['models'][mode] = dict(coef=w.tolist(),offset=(b-baseline).tolist(),holdout=test)
        print(mode,test,flush=True)
    path = root/'sector_prior.json'
    raw = (json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if path.exists():
        if raw!=path.read_bytes():
            raise ValueError('sector table already exists with other contents')
    else:
        with path.open('xb') as handle:
            handle.write(raw)
    for mode in MODES:
        _,digest = load_table(path,mode,sha256(raw).hexdigest())
    print('frozen',digest)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
