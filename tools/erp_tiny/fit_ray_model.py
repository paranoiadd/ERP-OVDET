"""Train angular offsets exclusively on Base GT. No validation detections or labels."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import V2, check, read, save, table
    from .edge_regression import aligned_iou, span
    from .edge_scene import DOMAINS
    from .fit_edge_scene import examples
    from .fit_quality import training_records, weight_by_class
    from .fit_scene_style import classify, fit
    from .ray_model import MODES, PARAMS, STYLE, basis, correct, load, mix, targets
    from .scene_style import features, load_model
except ImportError:
    from audit import V2, check, read, save, table
    from edge_regression import aligned_iou, span
    from edge_scene import DOMAINS
    from fit_edge_scene import examples
    from fit_quality import training_records, weight_by_class
    from fit_scene_style import classify, fit
    from ray_model import MODES, PARAMS, STYLE, basis, correct, load, mix, targets
    from scene_style import features, load_model


def optimize(x,y,weights):
    check(x.ndim==2 and len(x)>0 and y.shape==(len(x),4) and weights.shape==(len(x),)
          and np.isfinite(x).all() and np.isfinite(y).all() and np.all(weights>0),
          'invalid training records')
    penalty = PARAMS['ridge']*np.eye(x.shape[1])
    penalty[0,0] = 0.
    result = []
    for j,truth in enumerate(y.T):
        wt = weights
        scale = PARAMS['delta_pos' if j<2 else 'delta_extent']
        for _ in range(PARAMS['passes']):
            a = x.T*wt
            coef = np.linalg.solve(a@x+penalty,a@truth)
            error = np.abs(x@coef-truth)
            wt = weights*np.minimum(1.,scale/error.clip(1.e-12,None))
        result.append(coef)
    return np.column_stack(result)


def bank(x,y,labels,groups,mode):
    out = []
    for j in range(len(DOMAINS)):
        sel = groups==j
        coef = optimize(x[sel],y[sel],weight_by_class(labels[sel]))
        if mode=='offset':
            coef[:,2:] = 0.
        out.append(coef)
    return np.stack(out)


def style_training(root,style):
    path = root/'style_train.npz'
    check(sha256(path.read_bytes()).hexdigest()==style['train'],'different appearance training samples')
    _,_,truth = training_records()
    images = read(V2/'annotations/train_base.json')['images']
    eligible = np.array([bool(truth[im['id']]) for im in images])
    with np.load(path,allow_pickle=False) as f:
        check(np.array_equal(f['ids'],[im['id'] for im in images]),'different ordering')
        return f['values'][eligible]


def report_detector(src,name,route,mode,ious,truth):
    sizes = truth[:,2:]-truth[:,:2]
    for subset,ok in [('all',np.ones(len(ious),bool)),('small',sizes.prod(1)<=1024.)]:
        z = ious[ok]
        yield dict(input=src,coefficients=name,gate=route,method=mode,subset=subset,n=len(z),
                   mIoU=100.*float(z.mean()),hit50=100.*float(np.mean(z>=.5)),
                   hit75=100.*float(np.mean(z>=.75)),
                   mean_hits=100.*float(np.mean(z[:,None]>=np.linspace(.50,.95,10))))


def run(root):
    style = load_model(root/'scene_style.json',STYLE)
    base,novel,index,data = examples(root)
    check(style['base']==base and style['novel']==novel,'different vocabularies')
    bands = style_training(root,style)
    groups,held = index[:,0],index[:,1].astype(bool)
    check(len(groups)==len(bands)==2731 and int(held.sum())==528,'different fit split')
    doc = dict(base=base,novel=novel,domains=list(DOMAINS),style=STYLE,params=PARAMS,
               code={n+'.py':sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                     for n in ('fit_ray_model','ray_model','fit_edge_regression','fit_edge_scene',
                               'fit_scene_style','fit_cross_model','fit_quality')},models={})
    hold = {}
    offsets,stats = [],[]
    for name,(cues,idx,rows,raw,_,w,h) in data.items():
        truth = rows[:,2:]+raw*span(rows)
        y = targets(rows,truth,w,h)
        check(not np.isin(rows[:,0],novel).any(),'unexpected vocabulary')
        ix = ~held[idx]
        doc['models'][name] = {}
        for mode in MODES:
            x = basis(rows,w,h,mode)
            hold[name,mode] = bank(x[ix],y[ix],rows[ix,0],groups[idx[ix]],mode)
            params = bank(x,y,rows[:,0],groups[idx],mode)
            doc['models'][name][mode] = params.tolist()
            if mode=='size':
                for d,coef in zip(DOMAINS,params[:,0]):
                    offsets.append(dict(detector=name,domain=d,dx=coef[0],dy=coef[1],
                                      width_ratio=np.exp(coef[2]),height_ratio=np.exp(coef[3])))
    for name,(cues,idx,rows,raw,_,w,h) in data.items():
        pick = held[idx]
        rows,w,h,idx = rows[pick],w[pick],h[pick],idx[pick]
        truth = rows[:,2:]+raw[pick]*span(rows)
        iou = aligned_iou(rows[:,2:],truth)
        stats.extend(report_detector(name,'none','none','identity',iou,truth))
        for gate in ('bands','joint'):
            feats = features(bands,cues,gate)
            policy = fit(feats[~held],groups[~held])
            probs = classify(feats,policy)
            expected = style['holdout'][name+'_joint' if gate=='joint' else gate]['correct']
            check((probs[held].argmax(1)==groups[held]).sum()==expected,'gate holdout mismatch')
            for expert in data.keys():
                for mode in MODES:
                    x = basis(rows,w,h,mode)
                    revised = correct(rows,w,h,mix(x,probs[idx],hold[expert,mode]))
                    result = aligned_iou(revised,truth)
                    stats.extend(report_detector(name,expert,gate,mode,result,truth))
    raw = (json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    path = root/'ray_model.json'
    if path.exists():
        check(path.read_bytes()==raw,'different fit')
    else:
        save(path,raw)
    sha = sha256(raw).hexdigest()
    load(path,sha)
    table(root/'ray_offsets.csv',offsets)
    table(root/'ray_holdout.csv',stats)
    print(sha,len(offsets),len(stats),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
