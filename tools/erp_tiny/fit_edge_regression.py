"""Estimate box boundary residuals on correctly localized Base examples in the training split."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import check, save
    from .edge_regression import (BASIS, TYPES, PARAMS, aligned_iou, correction, design, features,
                                  load_model, move, span)
    from .fit_cross_model import CACHE, REFERENCE, TRAIN_SHA, TRAIN_TEACHER, inputs
    from .fit_quality import labels, weight_by_class
    from .fusion import intersection
except ImportError:
    from audit import check, save
    from edge_regression import (BASIS, TYPES, PARAMS, aligned_iou, correction, design, features,
                                 load_model, move, span)
    from fit_cross_model import CACHE, REFERENCE, TRAIN_SHA, TRAIN_TEACHER, inputs
    from fit_quality import labels, weight_by_class
    from fusion import intersection


def targets(rows,truth):
    """Match exactly as the training quality targets at IoU .50."""
    check(not (np.diff(rows[:,1])>0.).any(),'expected descending scores')
    affinity = intersection(rows[:,2:],truth[:,1:])*(rows[:,None,0]==truth[None,:,0])
    anchors,partners = [],[]
    for i in np.flatnonzero(affinity.max(1)>=PARAMS['min_iou']):
        j = int(affinity[i].argmax())
        if affinity[i,j]>=PARAMS['min_iou']:
            anchors.append(i)
            partners.append(j)
            affinity[:,j] = 0.
    idx = np.asarray(anchors,int)
    return idx,truth[np.asarray(partners,int),1:]


def samples(root):
    panels = {k:[] for k in TYPES}
    images = 0
    for banks,w,h,truth,novel,held in inputs(root):
        images += 1
        check(not np.isin(truth[:,0],list(novel)).any(),'a Novel target entered geometry training')
        for index,name in enumerate(TYPES):
            rows = banks[index]
            rows = rows[~np.isin(rows[:,0],list(novel))]
            if not len(rows):
                continue
            ix,gt = targets(rows,truth)
            check(np.array_equal(np.flatnonzero(labels(rows,truth)[:,0]),ix),'target assignment mismatch')
            if not len(ix):
                continue
            x,d = design(rows,banks[1-index],w,h)
            panels[name].append((rows[ix],gt,x[ix],d[ix],np.full(len(ix),w),np.full(len(ix),h),
                                 np.full(len(ix),held,bool)))
    return {k:tuple(np.concatenate(t) for t in zip(*r)) for k,r in panels.items()},images,sorted(novel)


def solve(x,y,weights,robust):
    check(len(y)>0 and x.shape[0]==len(y)==len(weights) and
          np.isfinite(x).all() and np.isfinite(y).all() and np.all(weights>0),'invalid samples')
    reg = np.eye(x.shape[1])*PARAMS['ridge']
    reg[0,0] = 0.
    w = weights
    for _ in range(PARAMS['passes'] if robust else 1):
        a = x.T*w
        beta = np.linalg.solve(a@x+reg,a@y)
        residual = np.abs((x*beta).sum(1)-y)
        w = weights*np.minimum(1.,PARAMS['transition']/residual.clip(1.e-10,None))
    return beta


def quality(iou):
    return (iou[:,None]>=np.linspace(.50,.95,10)).mean(1)


def learn(rows,truth,x,d,mode):
    target = (truth-rows[:,2:])/span(rows)
    weights = weight_by_class(rows[:,0].astype(int))
    edge = [solve(features(x,d,mode,k),target[:,k],weights,True).tolist() for k in range(4)]
    y = quality(aligned_iou(rows[:,2:],truth))
    q = solve(features(x,d,mode),y,weights,False)
    return dict(edges=edge,quality=q.tolist(),mean_quality=float(np.average(y,weights=weights)))


def summarize(iou,small):
    return dict(mean=float(iou.mean()),p75=float((iou>=.75).mean()),q=float(quality(iou).mean()),
                small_mean=float(iou[small].mean()),small_q=float(quality(iou[small]).mean()))


def run(root):
    panels,count,novel = samples(root)
    result = dict(used=count,train_sha256=TRAIN_SHA,student_sha256=REFERENCE,teacher_sha256=TRAIN_TEACHER,
                  observations_sha256=CACHE,novel=novel,params=PARAMS,holdout={},models={},
                  code={n+'.py':sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                        for n in ('fit_edge_regression','edge_regression','fit_cross_model','fit_quality',
                                  'fusion','geometry','consensus')})
    check(count==2731 and len(novel)==18,'unexpected number of training examples')
    for kind,(rows,gt,x,d,w,h,held) in panels.items():
        check(not np.isin(rows[:,0],novel).any() and held.any() and not held.all(),'invalid training set')
        raw = aligned_iou(rows[held,2:],gt[held])
        small = np.prod(gt[held,2:]-gt[held,:2],axis=1)<=32**2
        check(small.any(),'empty Base small-object holdout')
        scores = dict(total=len(rows),held=int(held.sum()),small=int(small.sum()),initial=summarize(raw,small))
        params = {}
        for mode in BASIS:
            fit = learn(rows[~held],gt[~held],x[~held],d[~held],mode)
            step,ratio = correction(x[held],d[held],mode,fit)
            iou = aligned_iou(move(rows[held],step,w[held],h[held]),gt[held])
            scores[mode] = summarize(iou,small)
            scores[mode]['quality_mse'] = float(((np.exp(ratio)*fit['mean_quality']-quality(raw))**2).mean())
            params[mode] = learn(rows,gt,x,d,mode)
        result['models'][kind] = params
        result['holdout'][kind] = scores
        print(kind,scores,flush=True)
    body = (json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    sha = sha256(body).hexdigest()
    path = root/'edge_model.json'
    if path.exists():
        check(path.read_bytes()==body,'calibration changed, choose another output directory')
    else:
        save(path,body)
    load_model(path,sha)
    print(sha)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
