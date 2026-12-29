"""Separate missing spatial coverage, label confusion and losses after strip fusion."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .prepare import native_key
    from .audit import annotation, check, masks, read, table
    from .domains import partition
    from .fusion import intersection, load_source
    from .horizon import layout
    from .horizon_audit import full, in_frame
    from .horizon_replay import unpack
except ImportError:
    from prepare import native_key
    from audit import annotation, check, masks, read, table
    from domains import partition
    from fusion import intersection, load_source
    from horizon import layout
    from horizon_audit import full, in_frame
    from horizon_replay import unpack


SCALES = {'last':'s30', 'f_dense_focus':'g_s30', 'f_dense':'h_s30'}
EMPTY = np.empty((0,6))


def coverage(boxes, labels, pred):
    """Coverage ignores competition for a detection. True final hits come from COCO matching."""
    if len(boxes)!=len(labels) or pred.ndim!=2 or pred.shape[1]!=6:
        raise ValueError('unexpected GT or detection shape')
    overlap = intersection(boxes,pred[:,2:])
    same = overlap * (labels[:,None]==pred[:,0])
    return (overlap>=.5).any(1),(same>=.5).any(1),(same>=.75).any(1)


def stages(global_ok, detail_any, detail_ok, hit):
    # Same-label overlaps from either view can be lost during the shared 100-box selection.
    # Do not attribute a specific case to NMS, ranking or competition without the pre-NMS logits.
    if not (np.all(detail_ok<=detail_any) and np.all(hit<=(global_ok|detail_ok))):
        raise ValueError('unexpected evidence for unmodified boxes')
    return {
        'no_candidate': ~global_ok & ~detail_any,
        'detail_wrong_only': ~global_ok & detail_any & ~detail_ok,
        'not_matched': (global_ok|detail_ok) & ~hit,
        'hit': hit,
    }


def decompose(gt, ids, by_image, shapes, native, detail, hit):
    states = defaultdict(lambda:np.zeros(len(ids),dtype=bool))
    for image,indices in by_image.items():
        im = gt.imgs[image]
        rows = [gt.anns[ids[i]] for i in indices]
        labels = np.asarray([a['category_id'] for a in rows])
        boxes = np.array([a['bbox'] for a in rows],float)
        boxes[:,2:] += boxes[:,:2]
        inside, height = in_frame(boxes,shapes[image])
        fixed, _ = in_frame(boxes,layout(im['width'],im['height'],'combo_thin30'))
        records = detail.get(image,EMPTY)
        naive, same, tight = coverage(boxes,labels,records)
        _, orig, _ = coverage(boxes,labels,native.get(image,EMPTY))
        stage = stages(orig,naive,same,hit[indices])
        check(np.all(sum(v.astype(int) for v in stage.values())==1),'failure bins must partition GT')
        for name, mask in dict(intact=inside, thin=fixed, enlarged=inside & (height>=16),
                               native_same=orig, detail_any=naive, detail_same=same, detail_75=tight,
                               detail_unique=~orig & same, native_unique=orig & ~same,
                               full_list=np.full(len(rows),len(records)==100),**stage).items():
            states[name][indices] = mask
    return states


def run(base):
    gt = annotation('novel')
    ids, image, groups = masks(gt)
    info, splits = partition(gt)
    indices = defaultdict(list)
    for i,k in enumerate(ids):
        indices[gt.anns[k]['image_id']].append(i)
    with (base/'horizon_replay.csv').open(encoding='utf-8-sig') as stream:
        replays = {r['job']:r for r in csv.DictReader(stream)}
    observed = {}
    for job in read(base/'plan.json')['queue']:
        name = job['id']
        if name not in replays and not (job['profile']=='combo30' and job['source'] in SCALES):
            continue
        folder = base/name
        if not (folder/'audit.json').is_file():
            continue
        meta = read(folder/'done.json')
        check(meta['job']==job and meta['predictions_sha256']==read(folder/'audit.json')['predictions_sha256'],
              'wrong student predictions')
        key = job['source']
        native = native_key(key)
        check(read(base/native/'done.json')['input_sha256']==meta['input_sha256'],'native weights')
        if key not in observed:
            observed[key] = load_source(base,native,gt.imgs.values())[0]
        if name in replays:
            path = folder/'windows.npz'
            check(replays[name]['predictions_sha256']==meta['predictions_sha256'] and
                  sha256(path.read_bytes()).hexdigest()==replays[name]['detail_sha256'],'wrong strip data')
            shapes = {i:layout(im['width'],im['height'],job['profile']) for i,im in gt.imgs.items()}
            with np.load(path,allow_pickle=False) as z:
                detail = unpack(z['rows'],shapes,list(gt.cats))
            detail_sha = meta['windows_sha256']
        else:
            fine = SCALES[key]
            fine_meta = read(base/fine/'done.json')
            check(fine_meta['input_sha256']==meta['input_sha256'] and fine_meta['job']['profile']=='triple',
                  'wrong full detail view')
            detail,detail_sha = load_source(base,fine,gt.imgs.values())
            shapes = {i:full(im['width'],im['height'],3.) for i,im in gt.imgs.items()}
        with np.load(folder/'per_gt.npz',allow_pickle=False) as z:
            check(np.array_equal(z['ids'],ids),'wrong GT order')
            hit = z['matches'][:,0].astype(bool)
        states = decompose(gt,ids,indices,shapes,observed[key],detail,hit)
        for desc, selected in zip(info,splits):
            if desc['group']!='full' and not desc['group'].startswith('resolution_'):
                continue
            for tag in ('coco_small','lt16','u8'):
                ix = groups[tag]
                ix = ix[selected[image[ix]].astype(bool)]
                if not len(ix):
                    continue
                for section, mask in [('all',np.ones(len(ix),bool)),
                                      ('inside_thin',states['thin'][ix]),('outside_thin',~states['thin'][ix])]:
                    keep = ix[mask]
                    if not len(keep):
                        continue
                    counts = {k:int(v[keep].sum()) for k,v in states.items() if k!='thin'}
                    yield dict(job=name,source=key,profile=job['profile'],group=desc['group'],
                               scenes=desc['scenes'],size=tag,section=section,gt=len(keep),**counts,
                               input_sha256=meta['input_sha256'],detail_sha256=detail_sha,
                               predictions_sha256=meta['predictions_sha256'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    base = cli.parse_args().base
    rows = list(run(base))
    table(base/'strip_stages.csv',rows)
    for r in rows:
        if (r['group'],r['size'],r['section'])==('full','coco_small','all'):
            print(r['job'],*(r[k] for k in ('gt','intact','detail_any','detail_same','detail_75','hit')))
