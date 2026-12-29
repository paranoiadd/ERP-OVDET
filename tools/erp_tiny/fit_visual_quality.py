"""Fit only train-crop residuals. Manual Base and pseudo Novel targets remain separate."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

try:
    from .audit import check, save
    from .clip_text import load as load_text
    from .clip_train_cache import load as load_training
    from .fit_quality import weight_by_class
    from .visual_quality import (BANKS, CONTROL, EXTRA, PARAMS, TARGETS, appearance,
                                 features, load_model)
except ImportError:
    from audit import check, save
    from clip_text import load as load_text
    from clip_train_cache import load as load_training
    from fit_quality import weight_by_class
    from visual_quality import (BANKS, CONTROL, EXTRA, PARAMS, TARGETS, appearance,
                                features, load_model)


def ridge(a,y,weights,penalty,offset=0.):
    """A fractional target encodes the mean match at ten independent IoUs."""
    if (not len(a) or y.shape!=(len(a),) or weights.shape!=y.shape or np.any(weights<=0) or
            np.any((y<0)|(y>1)) or penalty.shape!=(a.shape[1],) or np.any(penalty<0)):
        raise ValueError('invalid quality fit')
    def loss(b):
        z = a@b+offset
        reg = penalty*b
        return weights@(np.logaddexp(0.,z)-y*z)+.5*(reg@b),a.T@(weights*(expit(z)-y))+reg
    result = minimize(loss,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',
                      options=dict(maxiter=500,gtol=1e-6,ftol=1.e-11))
    check(result.success and np.isfinite(result.x).all(),'unsolved visual regression '+result.message)
    return result.x


def linear(x,y,labels,stop):
    a = x[:,:stop]
    mean,sd = a.mean(0),a.std(0).clip(.05,None)
    mean[0],sd[0] = 0.,1.
    penalty = np.full(stop,PARAMS['ridge'])
    penalty[0] = 0.
    v = ridge((a-mean)/sd,y,weight_by_class(labels),penalty)/sd
    v[0] -= mean@v
    return np.pad(v,(0,x.shape[1]-stop))


def visual_channels(visual,labels,y,offset):
    """Learn a centered residual direction per class, without a class frequency intercept."""
    models = {}
    for label in np.unique(labels):
        keep = labels==label
        u = visual[keep].astype(float)
        center = u.mean(0)
        u -= center
        v = ridge(u,y[keep],np.ones(len(u)),np.full(512,PARAMS['appearance_ridge']),offset[keep])
        models[str(label)] = np.r_[-center@v,v].tolist()
    return models


def fit(x,v,y,labels,channels):
    control = linear(x,y,labels,len(CONTROL))
    full = linear(x,y,labels,x.shape[1])
    result = dict(control=control.tolist(),full=full.tolist())
    if channels:
        result['channels'] = visual_channels(v,labels,y,x@full)
    return result


def metrics(x,v,y,labels,model):
    z = {k:x@model[k] for k in ('control','full')}
    if 'channels' in model:
        z['joint'] = z['full']+appearance(labels,v,model['channels'])
    return {k:dict(log_loss=float(np.mean(np.logaddexp(0.,w)-w*y)),
                   brier=float(np.mean((expit(w)-y)**2))) for k,w in z.items()}


def run(root):
    rows,visual,source = load_training(root)
    text,txt = load_text(root)
    classes = rows[:,3].astype(int)
    novel = sorted(set(classes[rows[:,2]==1].tolist()))
    x = features(classes,rows[:,4],rows[:,5:9],rows[:,9],rows[:,10],visual,text)
    doc = dict(params=PARAMS,columns=list(CONTROL+EXTRA),text=txt,training=source['npz_sha256'],
               code={n+'.py':sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                     for n in ('fit_visual_quality','visual_quality','fit_quality','clip_train_cache')},
               novel=novel,counts={},holdout={},models={})
    for bank in BANKS:
        is_novel = bank=='novel'
        mask = rows[:,2]==int(is_novel)
        check(np.all(np.isin(classes[mask],novel)==is_novel),'mixed training banks')
        doc['counts'][bank] = int(mask.sum())
        train = mask & (rows[:,1]==0)
        held = mask & (rows[:,1]==1)
        for target,col in zip(TARGETS,(11,12)):
            y = rows[:,col]
            mode = bank+'_'+target
            selected = fit(x[train],visual[train],y[train],classes[train],is_novel)
            summary = metrics(x[held],visual[held],y[held],classes[held],selected)
            doc['holdout'][mode] = dict(rows=int(held.sum()),scores=summary)
            print(mode,doc['holdout'][mode],flush=True)
            doc['models'][mode] = fit(x[mask],visual[mask],y[mask],classes[mask],is_novel)
    out = root/'visual_quality.json'
    body = (json.dumps(doc,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if out.exists():
        check(out.read_bytes()==body,'do not overwrite a different calibration')
    else:
        save(out,body)
    digest = sha256(body).hexdigest()
    load_model(out,digest,txt)
    print('visual table',digest)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
