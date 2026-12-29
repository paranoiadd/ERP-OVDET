"""Fit residuals and scene assignment on Base training data. Evaluation image IDs are never used."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

try:
    from .audit import V2, check, read, save, table
    from .edge_infer import MODEL
    from .edge_regression import SELF, TYPES, design, load_model, span
    from .edge_scene import DOMAINS, PARAMS, augmented, classification, context, load
    from .fit_cross_model import inputs
    from .fit_edge_regression import solve, targets
    from .fit_quality import training_records, weight_by_class
except ImportError:
    from audit import V2, check, read, save, table
    from edge_infer import MODEL
    from edge_regression import SELF, TYPES, design, load_model, span
    from edge_scene import DOMAINS, PARAMS, augmented, classification, context, load
    from fit_cross_model import inputs
    from fit_edge_regression import solve, targets
    from fit_quality import training_records, weight_by_class


def sources(split):
    meta = V2.parent/'v1/manifests/image_id_map.jsonl'
    rules = read(V2/'manifests/split_rules.json')
    check(sha256(meta.read_bytes()).hexdigest()==rules['parent_checksums_sha256']['manifests/image_id_map.jsonl'],
          'image map changed')
    return {r['image_id']:r['source'] for r in map(json.loads,meta.read_bytes().splitlines())
            if r['exported'] and r['split']==split}


def examples(root):
    held,novel,gt = training_records()
    groups = sources('train')
    images = [im for im in read(V2/'annotations/train_base.json')['images'] if gt[im['id']]]
    base = sorted({int(r[0]) for boxes in gt.values() for r in boxes})
    check(len(images)==2731 and len(base)==50 and not set(base)&set(novel),'wrong supervision')
    scene,samples = {k:[] for k in TYPES},{k:[] for k in TYPES}
    idx = []
    stream = iter(inputs(root))
    empty = np.empty((0,6))
    for position,im in enumerate(images):
        i = im['id']
        (a,b),w,h,truth,mask,frozen = next(stream)
        check(im['width']==w and im['height']==h and frozen==held[i] and
              np.array_equal(truth,np.asarray(gt[i])) and sorted(mask)==novel,'training image mismatch')
        idx.append((DOMAINS.index(groups[i]),frozen))
        for k,rows in zip(TYPES,(a,b)):
            scene[k].append(context(rows,base))
            valid = rows[np.isin(rows[:,0],base)]
            if not len(valid):
                continue
            selected,matched = targets(valid,truth)
            if not len(selected):
                continue
            det = valid[selected]
            x,_ = design(det,empty,w,h)
            samples[k].append((np.full(len(det),position),det,(matched-det[:,2:])/span(det),
                               x,np.full(len(det),w),np.full(len(det),h)))
    check(next(stream,None) is None,'unexpected training input')
    return base,novel,np.array(idx,int),{k:(np.array(scene[k]),*[np.concatenate(v)
        for v in zip(*samples[k])]) for k in TYPES}


def classifier(z,domains):
    check(z.ndim==2 and z.shape[0]==len(domains) and set(domains)==set(range(len(DOMAINS))),
          'missing training source')
    labels = np.eye(len(DOMAINS))[domains]
    shape = (z.shape[1]+1,len(DOMAINS))
    x = np.column_stack((np.ones(len(z)),z))
    def loss(v):
        params = v.reshape(shape)
        p = classification(z,params)
        ridge = PARAMS['scene_ridge']*params
        ridge[0] = 0.
        value = -(labels*np.log(p.clip(1.e-90,None))).sum()+.5*np.sum(ridge*params)
        return value,(x.T@(p-labels)+ridge).ravel()
    result = minimize(loss,np.zeros(np.prod(shape)),method='L-BFGS-B',jac=True,
                      options=dict(maxiter=500,gtol=1.e-6,ftol=1.e-11))
    check(result.success and np.isfinite(result.x).all(),'scene fit did not converge')
    return result.x.reshape(shape)


def fit_edges(x,truth,categories):
    weights = weight_by_class(categories)
    return np.array([solve(x,truth[:,j],weights,True) for j in range(4)])


def run(root):
    previous = load_model(root/'edge_model.json',MODEL)
    base,novel,index,data = examples(root)
    check(previous['novel']==novel,'wrong Novel classes')
    groups,held = index[:,0],index[:,1].astype(bool)
    result = dict(base=base,novel=novel,params=PARAMS,domains=list(DOMAINS),parent=MODEL,
                  code={n+'.py':sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                        for n in ('fit_edge_scene','edge_scene','edge_regression','fit_edge_regression',
                                  'fit_cross_model','fit_quality')},models={},holdout={})
    report = []
    for k,(features,ix,rows,target,x,w,h) in data.items():
        y = groups[ix]
        labels = rows[:,0].astype(int)
        plain = x[:,:len(SELF)]
        pooled = fit_edges(plain,target,labels)
        check(np.allclose(pooled,previous['models'][k]['self']['edges'],atol=1.e-8,rtol=1.e-7),
              'did not reconstruct the same pooled correction')
        interim = classifier(features[~held],groups[~held])
        proba = classification(features[held],interim)
        lookup = groups[held]
        correct = int((proba.argmax(1)==lookup).sum())
        result['holdout'][k] = dict(images=len(lookup),correct=correct,
            nll=float(-np.log(proba[np.arange(len(lookup)),lookup]).mean()),
            by_domain={domain:dict(images=int((lookup==j).sum()),
                correct=int(((lookup==j)&(proba.argmax(1)==j)).sum()))
                       for j,domain in enumerate(DOMAINS)})
        m = dict(pooled=pooled.tolist(),classifier=classifier(features,groups).tolist(),known={},excluded={})
        for j,name in enumerate(DOMAINS):
            yes = y==j
            n = int(yes.sum())
            check(n>0,'missing training matches '+k+' '+name)
            local = fit_edges(plain[yes],target[yes],labels[yes])
            # Dampen sparse experts toward no movement, particularly for rare detector matches.
            m['known'][name] = (n/(n+PARAMS['prior'])*local).tolist()
            m['excluded'][name] = fit_edges(plain[~yes],target[~yes],labels[~yes]).tolist()
            left,right = target[yes,:2],target[yes,2:]
            dx,dy = np.median((left+right)*.5,axis=0)
            dw,dh = np.median(right-left,axis=0)
            report.append(dict(detector=k,training_source=name,images=int((groups==j).sum()),matches=n,
                               center_dx=dx,center_dy=dy,width_change=dw,height_change=dh))
        for mode in ('direct','sphere'):
            aug = augmented(rows,w,h,x,features[ix],mode)
            m[mode] = fit_edges(aug,target,labels).tolist()
        result['models'][k] = m
        print(k,result['holdout'][k],flush=True)
    raw = (json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    out = root/'edge_scene.json'
    if out.exists():
        check(raw==out.read_bytes(),'do not replace an existing scene model')
    else:
        save(out,raw)
    h = sha256(raw).hexdigest()
    load(out,h)
    table(root/'edge_train_sources.csv',report)
    print(h)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
