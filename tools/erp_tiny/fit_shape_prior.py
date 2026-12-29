"""Learn category-specific geometry corrections from train_base and training-view boxes."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

try:
    from .base_views import manifest, unpack
    from .fit_quality import labels, training_records
    from .fit_sector_prior import VIEWS, TEACHER
    from .micro import positive
    from .quality import REFERENCE, vote
    from .scene import TRAIN_SHA
    from .shape_prior import COLUMNS, COMMON, GROUPS, PARAMS, features, load_shape
except ImportError:
    from base_views import manifest, unpack
    from fit_quality import labels, training_records
    from fit_sector_prior import VIEWS, TEACHER
    from micro import positive
    from quality import REFERENCE, vote
    from scene import TRAIN_SHA
    from shape_prior import COLUMNS, COMMON, GROUPS, PARAMS, features, load_shape


TEACHERS = dict(teacher=TEACHER, micro='3bbca18f92b8aa3a857b5dc8a6082a452d155e25626f6b63833b15dea33d3071')
SEED = 3407


def samples(root,bank):
    images = manifest()
    held, novel, truth = training_records()
    body = (root/bank/'teacher.json').read_bytes()
    teacher = json.loads(body)
    archive = root/'base_views/base_views.npz'
    info = json.loads((archive.parent/'done.json').read_bytes())
    if (sha256(body).hexdigest()!=TEACHERS[bank] or teacher['images']!=images or
            teacher['info']['train_sha256']!=TRAIN_SHA or sha256(archive.read_bytes()).hexdigest()!=VIEWS or
            info['views_sha256']!=VIEWS or info['input_sha256']!=REFERENCE or
            info['train_sha256']!=TRAIN_SHA or info['job']['profile']!='base_views'):
        raise ValueError('different training images, teacher or detector')
    pseudo = defaultdict(list)
    for a in teacher['annotations']:
        if a['category_id'] not in novel or not positive(a):
            continue
        x,y,w,h = a['bbox']
        pseudo[a['image_id']].append([a['category_id'],x,y,x+w,y+h])
    n = sum(map(len,pseudo.values()))
    if n!={'micro':18604,'teacher':16251}[bank]:
        raise ValueError('teacher operating point changed')
    chunks = []
    with np.load(archive,allow_pickle=False) as f:
        packed = dict(f)
    for im,views,raw in unpack(images,packed):
        key,w,h = im['id'],im['width'],im['height']
        det = vote(raw,views,w,h)
        # Fit against the same-class, one-to-one teacher agreement event. Keep
        # images with no teacher boxes. Unmatched examples include teacher misses.
        is_novel = np.isin(det[:,0],novel)
        keep = is_novel | bool(truth[key])
        det, is_novel = det[keep],is_novel[keep]
        if not len(det):
            continue
        y = np.zeros(len(det))
        for mask,targets in ((is_novel,pseudo[key]),(~is_novel,truth[key])):
            if mask.any() and targets:
                y[mask] = labels(det[mask],np.array(targets))[:,0]
        # Each proxy and each human-label fit will use its own subset below.
        chunks.append((features(det,w,h),features(det,w,h,True),det[:,0].astype(int),y,
                       np.full(len(det),held[key],bool)))
    values = [np.concatenate(v) for v in zip(*chunks)]
    return novel,values,n


def permute(x,classes,seed=SEED):
    """Destroy geometry correspondence within class, size stratum and format."""
    if x.ndim!=2 or x.shape!=(len(classes),len(COLUMNS)):
        raise ValueError('bad geometry matrix')
    group = np.column_stack((classes,np.floor(x[:,2]*2),x[:,5]))
    _,ids = np.unique(group,axis=0,return_inverse=True)
    order = np.argsort(ids,kind='stable')
    rng = np.random.default_rng(seed)
    mapping = np.arange(len(classes))
    for ix in np.split(order,np.flatnonzero(np.diff(ids[order]))+1):
        mapping[ix] = rng.permutation(ix)
    out = x.copy()
    out[:,COMMON:] = x[mapping,COMMON:]
    return out,int(np.sum(mapping!=np.arange(len(classes))))


def logistic(x,y,columns):
    """Penalized logistic regression with two symmetric half-observations."""
    if (not len(x) or x.shape!=(len(y),len(COLUMNS)) or len(set(columns))!=len(columns) or
            0 not in columns or np.any(x[:,0]!=1) or np.any((y!=0)&(y!=1)) or not np.isfinite(x).all()):
        raise ValueError('invalid fitting inputs')
    a = x[:,columns]
    penalty = np.eye(len(columns))*PARAMS['regularization']
    penalty[0,0] = 0.
    beta = np.zeros(len(columns))
    beta[0] = np.log((y.sum()+.5)/(len(y)-y.sum()+.5))

    def cost(v):
        z = a@v
        return (np.sum(np.logaddexp(0.,z)-y*z)+.5*v@penalty@v+
                np.logaddexp(0.,v[0])-.5*v[0])
    for _ in range(60):
        p = expit(a@beta)
        b = expit(beta[0])
        grad = a.T@(p-y)+penalty@beta
        grad[0] += b-.5
        h = (a.T*(p*(1.-p)))@a+penalty
        h[0,0] += b*(1.-b)
        step = np.linalg.solve(h,grad)
        if grad@step<1.e-10:
            break
        current = cost(beta)
        while cost(beta-step)>current:
            step *= .5
            if np.max(np.abs(step))<1.e-12:
                raise RuntimeError('no descent')
        beta -= step
    else:
        raise RuntimeError('geometry optimizer did not converge')
    result = np.zeros(len(COLUMNS))
    result[list(columns)] = beta
    return result


def fit(x,y,classes,novel,mode):
    changed = 0
    if mode=='shuffle':
        x,changed = permute(x,classes)
        if changed==0:
            raise ValueError('ineffective permutation')
    common = tuple(range(COMMON))
    simple,full = [],[]
    pooled = mode in ('pooled','base')
    for k in (None,) if pooled else novel:
        use = classes==k if k is not None else np.ones(len(y),bool)
        simple.append(logistic(x[use],y[use],common))
        full.append(logistic(x[use],y[use],common+GROUPS[mode]))
    return np.asarray(simple),np.asarray(full),changed


def loss(x,y,classes,novel,params):
    ix = np.searchsorted(novel,classes) if len(params)>1 else np.zeros(len(classes),int)
    z = (x*params[ix]).sum(1)
    return float(np.mean(np.logaddexp(0.,z)-z*y))


def learn(root,bank):
    novel,(flat,angular,cat,y,held),count = samples(root,bank)
    doc = dict(params=PARAMS,novel=novel,teacher=bank,teacher_sha256=TEACHERS[bank],
               training_sha256=TRAIN_SHA,views_sha256=VIEWS,checkpoint=REFERENCE,
               accepted=count,seed=SEED,models={},counts={},code={})
    for name in ('fit_shape_prior','shape_prior','fit_quality','base_views','geometry','micro',
                 'sector_prior','quality','consensus','fusion'):
        doc['code'][name+'.py'] = sha256(Path(__file__).with_name(name+'.py').read_bytes()).hexdigest()
    for k in novel:
        m = cat==k
        doc['counts'][str(k)] = dict(proposals=int(m.sum()),matched=int(y[m].sum()),
                                     tiny=int(np.sum(m&(flat[:,2]<-.5))))
    for mode in GROUPS:
        use = np.isin(cat,novel) if mode!='base' else ~np.isin(cat,novel)
        x = angular if mode=='angular' else flat
        train,test = use&~held,use&held
        p,q,num = fit(x[train],y[train],cat[train],novel,mode)
        holdout = dict(rows=int(test.sum()),positives=int(y[test].sum()),changed=num,
                       control_loss=loss(x[test],y[test],cat[test],novel,p),
                       full_loss=loss(x[test],y[test],cat[test],novel,q))
        p,q,num = fit(x[use],y[use],cat[use],novel,mode)
        residual = np.broadcast_to(q-p,(len(novel),len(COLUMNS)))
        doc['models'][mode] = dict(residual=residual.tolist(),holdout=holdout,
                                   examples=int(use.sum()),positives=int(y[use].sum()),changed=num)
        print(bank,mode,int(use.sum()),int(y[use].sum()),holdout,flush=True)
    if doc['models']['shuffle']['residual']==doc['models']['joint']['residual']:
        raise ValueError('permutation did not change model')
    dst = root/('shape_prior_'+bank+'.json')
    out = (json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if dst.exists():
        if dst.read_bytes()!=out:
            raise ValueError('existing prior was not reproduced')
    else:
        with dst.open('xb') as stream:
            stream.write(out)
    for mode in GROUPS:
        load_shape(dst,mode,sha256(out).hexdigest())
    print(dst.name,sha256(out).hexdigest())


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--bank',choices=tuple(TEACHERS),default='micro')
    learn(**vars(cli.parse_args()))
