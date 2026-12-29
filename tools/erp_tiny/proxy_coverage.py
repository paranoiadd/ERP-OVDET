"""Measure overlap with independent training pseudo boxes before one-to-one filtering."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .audit import check, read, table
    from .fit_shape_prior import (REFERENCE, TEACHERS, TRAIN_SHA, VIEWS, manifest, positive,
                                  training_records, unpack, vote)
    from .fusion import intersection
    from .geometry import canonical_short
except ImportError:
    from audit import check, read, table
    from fit_shape_prior import (REFERENCE, TEACHERS, TRAIN_SHA, VIEWS, manifest, positive,
                                 training_records, unpack, vote)
    from fusion import intersection
    from geometry import canonical_short


OUTCOMES = ('same50','other50','near30','below30')


def covered(detections,queries):
    """Status of every query. Count a same-class hit even when a wrong label has higher IoU."""
    check(detections.ndim==queries.ndim==2 and detections.shape[1]==6 and queries.shape[1]==5
          and np.isfinite(detections).all() and np.isfinite(queries).all(),'invalid input boxes')
    if not len(detections) or not len(queries):
        return np.full(len(queries),3,int)
    overlap = intersection(detections[:,2:],queries[:,1:])
    same = (detections[:,None,0]==queries[None,:,0])
    peak = overlap.max(0)
    return np.select([((overlap>=.5)&same).any(0),peak>=.5,peak>=.3],[0,1,2],3)


def run(root):
    imgs = manifest()
    held,novel,_ = training_records()
    path = root/'base_views/base_views.npz'
    teacher = root/'micro/teacher.json'
    obs = read(path.parent/'done.json')
    bank = read(teacher)
    check(sha256(teacher.read_bytes()).hexdigest()==TEACHERS['micro'] and bank['images']==imgs and
          bank['info']['train_sha256']==TRAIN_SHA and sha256(path.read_bytes()).hexdigest()==VIEWS and
          obs['views_sha256']==VIEWS and obs['train_sha256']==TRAIN_SHA and
          obs['job']['profile']=='base_views' and obs['input_sha256']==REFERENCE,'wrong training inputs')
    names = {a['id']:a['name'] for a in bank['categories']}
    groups = defaultdict(list)
    for a in bank['annotations']:
        if a['category_id'] in novel and positive(a):
            x,y,w,h = a['bbox']
            groups[a['image_id']].append([a['category_id'],x,y,x+w,y+h])
    check(len(imgs)==2865 and sum(map(len,groups.values()))==18604,'unexpected training sample')
    with np.load(path,allow_pickle=False) as z:
        packed = dict(z)
    counts = defaultdict(Counter)
    for im,views,raw in unpack(imgs,packed):
        key,w,h = im['id'],im['width'],im['height']
        if key not in groups:
            continue
        q = np.array(groups[key])
        short = canonical_short(q[:,1:],w,h)
        for mode,det in (('voted',vote(raw,views,w,h)),('all_views',np.concatenate(raw))):
            for cat,s,k in zip(q[:,0],short,covered(det,q)):
                for split,group in (('all','all'),('all',names[int(cat)]),
                                    ('held' if held[key] else 'fit','all')):
                    counts[mode,split,group,'lt32' if s<32 else 'ge32'][OUTCOMES[k]] += 1
    rows = []
    for (mode,split,label,size),record in sorted(counts.items()):
        rows.append(dict(mode=mode,split=split,label=label,native=size,total=sum(record.values()),
                         **{k:record[k] for k in OUTCOMES},teacher_sha256=TEACHERS['micro'],
                         views_sha256=VIEWS))
        if label==split=='all':
            print(mode,size,sum(record.values()),dict(record))
    for mode in ('voted','all_views'):
        check(sum(r['total'] for r in rows if r['mode']==mode and r['split']==r['label']=='all')==18604,
              'incomplete proxy coverage')
    table(root/'proxy_coverage.csv',rows)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
