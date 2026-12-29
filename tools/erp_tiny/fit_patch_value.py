"""Estimate crop utility from training predictions and train-only teacher agreement."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import check, save
    from .clip_rank import margin
    from .clip_text import load as load_text
    from .clip_train_cache import load as training
    from .patch_value import COLS, LIMIT, PARAMS, POLICIES, fit, load, lookup, request
except ImportError:
    from audit import check, save
    from clip_rank import margin
    from clip_text import load as load_text
    from clip_train_cache import load as training
    from patch_value import COLS, LIMIT, PARAMS, POLICIES, fit, load, lookup, request


def assess(records,table):
    images,labels,scores,short,signal,target = records
    expected,_,quality,slope,_ = lookup(table,labels,scores,short).T
    enriched = (quality+slope*(signal-expected)).clip(0.,1.)
    base = (quality-target)**2
    corrected = (enriched-target)**2
    results = dict(rows=len(labels),images=len(np.unique(images)),before=float(base.mean()),
                   after=float(corrected.mean()),policies={})
    for mode in ('tiny4','random4','value4','value8'):
        mask,_ = request(images,labels,scores,short,table,POLICIES[mode])
        results['policies'][mode] = dict(requests=int(mask.sum()),
            mse=float(np.where(mask,corrected,base).mean()),small=int((mask&(short<32)).sum()))
    return results


def run(root):
    rows,vec,source = training(root)
    text,h = load_text(root)
    keep = rows[:,2]==1
    rows,vec = rows[keep],vec[keep]
    images = rows[:,0].astype(int)
    held = rows[:,1].astype(bool)
    labels = rows[:,3].astype(int)
    dims = rows[:,9:11]
    resize = np.min([1333.,800.]/dims,axis=1)
    native = np.floor(dims*resize[:,None]+.5)/dims
    short = np.min((rows[:,7:9]-rows[:,5:7])*native,axis=1)
    evidence = np.clip(.25*margin(vec,text,labels),-LIMIT,LIMIT)
    check(len(rows)==60201 and held.sum()==11766 and
          not set(images[held]).intersection(images[~held]),'invalid training fold')
    records = (images,labels,rows[:,4],short,evidence,rows[:,12])
    fold = fit(*(x[~held] for x in records[1:]))
    holdout = assess([x[held] for x in records],fold)
    print(holdout,flush=True)
    doc = dict(params=PARAMS,columns=list(COLS),text=h,train_cache=source['npz_sha256'],
               code={k+'.py':sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                     for k in ('clip_train_cache','clip_rank','fit_patch_value','patch_value')},
               model=fit(*records[1:]),holdout=holdout)
    body = (json.dumps(doc,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    path = root/'patch_value.json'
    if path.exists():
        check(path.read_bytes()==body,'different training summary')
    else:
        save(path,body)
    digest = sha256(body).hexdigest()
    load(path,digest,h)
    print('priority table',digest)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
