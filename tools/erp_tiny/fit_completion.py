"""Fit alternate labels only on training views and reliable training pseudo boxes."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import check, save
    from .completion import (N_BINS, PARAMS, accumulate, candidates, fit, load_model,
                             opportunities, replace, targets)
    from .fit_shape_prior import (REFERENCE, TEACHERS, TRAIN_SHA, VIEWS, manifest, positive,
                                  training_records, unpack, vote)
except ImportError:
    from audit import check, save
    from completion import (N_BINS, PARAMS, accumulate, candidates, fit, load_model,
                            opportunities, replace, targets)
    from fit_shape_prior import (REFERENCE, TEACHERS, TRAIN_SHA, VIEWS, manifest, positive,
                                 training_records, unpack, vote)


def samples(root):
    images = manifest()
    folds,novel,_ = training_records()
    raw = (root/'micro/teacher.json').read_bytes()
    path = root/'base_views/base_views.npz'
    obs = json.loads((path.parent/'done.json').read_bytes())
    bank = json.loads(raw)
    check(sha256(raw).hexdigest()==TEACHERS['micro'] and bank['images']==images and
          bank['info']['train_sha256']==TRAIN_SHA and sha256(path.read_bytes()).hexdigest()==VIEWS and
          obs['views_sha256']==VIEWS and obs['train_sha256']==TRAIN_SHA and
          obs['job']['profile']=='base_views' and obs['input_sha256']==REFERENCE,'different donor source')
    records = defaultdict(list)
    for ann in bank['annotations']:
        if ann['category_id'] in novel and positive(ann):
            x,y,w,h = ann['bbox']
            records[ann['image_id']].append([ann['category_id'],x,y,x+w,y+h])
    check(len(images)==2865 and sum(map(len,records.values()))==18604,'wrong training images')
    with np.load(path,allow_pickle=False) as data:
        pack = dict(data)
    for im,views,raw in unpack(images,pack):
        i,w,h = im['id'],im['width'],im['height']
        det = vote(raw,views,w,h)
        pool = np.concatenate(raw)
        obs = opportunities(det,pool,novel,w,h)
        y = targets(det,pool,np.asarray(records[i]),novel,obs)
        yield folds[i],det,obs,y,novel


def assess(held,model,novel,mode):
    groups,changed,gained,events,before,after = 0,0,0,0,0.,0.
    for rows,obs,y in held:
        groups += 1
        _,hit = replace(rows,obs,model,novel,mode)
        z = candidates(obs,model,mode)[obs.eligible]
        v = y[obs.eligible]
        events += len(z)
        before += float(np.sum((z-v)**2))
        after += float(-np.sum(np.where(v,np.log(z),np.log1p(-z))))
        if hit:
            changed += 1
            k = int(np.where(obs.donor==hit['donor'])[0][0])
            c = int(np.searchsorted(novel,hit['label']))
            gained += int(y[k,c])
    return dict(images=groups,swaps=changed,correct=gained,eligible=events,
                brier=before/events,log_loss=after/events)


def run(root):
    exposure,hits = np.zeros((2,2,71,18,N_BINS),np.int64)
    held = []
    for fold,det,obs,y,novel in samples(root):
        accumulate(exposure[int(fold)],hits[int(fold)],obs,y)
        if fold:
            held.append((det,obs,y))
    check(len(held)==542,'changed holdout split')
    model = fit(exposure[0],hits[0])
    report = {mode:assess(held,model,novel,mode) for mode in
              ('transition','joint','shuffle','forced','forced_shuffle')}
    check(report['joint']['swaps']==report['shuffle']['swaps'] and
          report['forced']['swaps']==report['forced_shuffle']['swaps'],'different substitution budget')
    doc = dict(code={k+'.py':sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                     for k in ('completion','fit_completion','micro','quality','base_views','fusion','geometry')},
               images=2865,positives=18604,views_sha256=VIEWS,novel=novel,train_sha256=TRAIN_SHA,
               teacher_sha256=TEACHERS['micro'],student_sha256=REFERENCE,params=PARAMS,
               counts=[int(v.sum()) for v in hits],exposure=exposure.sum(0).tolist(),
               hits=hits.sum(0).tolist(),holdout=report)
    body = (json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    target = root/'completion.json'
    if target.exists():
        check(target.read_bytes()==body,'different fitted transitions')
    else:
        save(target,body)
    h = sha256(body).hexdigest()
    load_model(target,h)
    print('eligible positive assignments',doc['counts'],'training scene holdout',report,h)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
