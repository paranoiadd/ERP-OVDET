"""Equal-budget diagnostic of scene selection. Route images without reading their object labels."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

try:
    from .audit import V2, annotation, check, masks, read, table
    from .paired import calculate
    from .size_policy import choose_size
    from .support import classes
except ImportError:
    from audit import V2, annotation, check, masks, read, table
    from paired import calculate
    from size_policy import choose_size
    from support import classes


def groups_for(ids, ims, sources):
    eligible, source_groups, size_groups = [], [], []
    for k in ids:
        w, h = ims[k]['width'], ims[k]['height']
        eligible.append(choose_size(w,h,'triple') in ('large','double'))
        size_groups.append((w,h))
        source_groups.append((w,h,sources[k]))
    return np.array(eligible), {'resolution':size_groups,'source_resolution':source_groups}


def randomize(active, eligible, groups, draws, seed):
    if len(groups)!=len(active) or eligible.shape!=active.shape or np.any(active & ~eligible):
        raise ValueError('unexpected scene eligibility')
    rng = np.random.default_rng(seed)
    by_group = defaultdict(list)
    for idx in np.flatnonzero(eligible):
        by_group[groups[idx]].append(idx)
    matrix = np.zeros((draws,len(groups)), bool)
    for key, positions in sorted(by_group.items()):
        k = int(active[positions].sum())
        if not k:
            continue
        if k == len(positions):
            matrix[:,positions] = True
        else:
            sample = rng.random((draws,len(positions)))
            selected = np.argpartition(sample, k-1, axis=1)[:,:k]
            matrix[np.arange(draws)[:,None], np.asarray(positions)[selected]] = True
        check(np.all(matrix[:,positions].sum(1)==k), 'changed resolution or source budget')
    check(np.all(matrix.sum(1)==active.sum()),'changed forward count')
    return matrix


def virtual_dataset(gt, low, high):
    # Interleave both versions to preserve COCO's stable image order at tied scores.
    rank = {k:2*i+1 for i,k in enumerate(sorted(gt.imgs))}
    images, annotations, rows = [], [], []
    for option, detections in enumerate((low,high)):
        images.extend(dict(im, id=rank[k]+option) for k,im in gt.imgs.items())
        for ann in gt.anns.values():
            annotations.append(dict(ann, id=len(annotations)+1, image_id=rank[ann['image_id']]+option))
        rows.extend(dict(r, image_id=rank[r['image_id']]+option) for r in detections
                    if r['category_id'] in gt.cats)
    alt = COCO()
    alt.dataset = dict(info={}, categories=gt.dataset['categories'], images=images, annotations=annotations)
    with redirect_stdout(io.StringIO()):
        alt.createIndex()
    return alt, rows


def weights(flags):
    # The all-ones row only validates the full two-copy reference against pycocotools.
    if flags.ndim != 2 or flags.dtype != np.bool_:
        raise ValueError('choices must be boolean')
    out = np.ones((len(flags)+1, 2*flags.shape[1]), dtype=np.int32)
    out[1:,0::2], out[1:,1::2] = ~flags, flags
    return out


def original(base, key):
    f = base/key
    meta, result = read(f/'done.json'), read(f/'audit.json')
    blob = (f/'predictions.bbox.json').read_bytes()
    check(sha256(blob).hexdigest()==meta['predictions_sha256']==result['predictions_sha256'],key+' evidence')
    return meta, json.loads(blob), result


def matched(low, high, live, chosen):
    by_id = defaultdict(list)
    for option, records in enumerate((low,high)):
        for r in records:
            if chosen[r['image_id']]==bool(option):
                by_id[r['image_id']].append(r)
    for r in live:
        k = r['image_id']
        if not by_id[k] or r!=by_id[k].pop(0):
            raise ValueError('live branch changed class, order, position or score on image '+str(k))
    if any(by_id.values()):
        raise ValueError('missing live predictions')


def assess(base, low, high, live, gt, sources, draws):
    names = [low, high, live]
    records = [original(base, k) for k in names]
    check(len({meta['input_sha256'] for meta,_,_ in records})==1, 'unmatched checkpoint')
    check([m['job']['profile'] for m,_,_ in records]==['combo_align_odds','combo_multi_vote','combo_scene'],
          'wrong comparison profiles')
    ids = sorted(gt.imgs)
    eligible, groupings = groups_for(ids,gt.imgs,sources)
    routing = read(base/live/'timing.json')['choices']
    chosen = {k:routing[str(k)]=='adjacent' for k in ids}
    matched(*(values for _,values,_ in records), chosen)
    active = np.array([chosen[k] for k in ids])
    flags = np.zeros((3+len(groupings)*draws,len(ids)), bool)
    flags[1], flags[2] = True, active
    sections = {}
    for v, (scheme, groups) in enumerate(groupings.items()):
        interval = slice(3+v*draws,3+(v+1)*draws)
        sections[scheme] = interval
        flags[interval] = randomize(active, eligible, groups, draws, 3407+v)
    alt, detections = virtual_dataset(gt, records[0][1], records[1][1])
    outcomes = calculate(alt, detections, weights(flags))
    _, meta, _ = classes(gt)
    common = np.asarray([bool(r['supported']) for r in meta.values() if r['small_gt']])
    stats = {k:a[:,1:].mean(0) for k,a in outcomes.items()}
    for k, a in stats.items():
        for idx,(_,_,report) in enumerate(records):
            check(abs(a[idx]-report['scores']['Novel_'+k])<1e-6, 'rerouting changed '+names[idx]+' '+k)
    stats['common_AP_s'] = outcomes['AP_s'][common,1:].mean(0)
    gt_ids, image, masks_by_group = masks(gt)
    counts = []
    for label in (low,high):
        with np.load(base/label/'per_gt.npz',allow_pickle=False) as data:
            check(np.array_equal(data['ids'],gt_ids),'unexpected GT order')
            hit = data['matches'][:,0].astype(bool)
        counts.append({g:np.bincount(image[idx],weights=hit[idx],minlength=len(ids))
                       for g,idx in masks_by_group.items() if g in ('u8','lt16','coco_small')})
    for g in counts[0]:
        hits = counts[0][g].sum()+flags @ (counts[1][g]-counts[0][g])
        for idx,(_,_,report) in enumerate(records):
            check(abs(hits[idx]*100./len(masks_by_group[g])-report['slices'][g]['match50'])<1e-6,
                  'routing changed '+names[idx]+' '+g+' hit counts')
        stats[g+'_hits'] = hits
    rows = []
    for scheme,interval in sections.items():
        for metric, values in stats.items():
            null = values[interval]
            expected = float(np.mean(null))
            lo, hi = np.percentile(null,[2.5,97.5])
            rows.append(dict(job=live, scheme=scheme, selected=int(active.sum()), eligible=int(eligible.sum()),
                             metric=metric, pair=float(values[0]), vote=float(values[1]), actual=float(values[2]),
                             random_mean=expected, random_low=float(lo), random_high=float(hi),
                             excess=float(values[2])-expected,
                             fraction_at_least=float(np.mean(null>=values[2]-1e-9)), draws=draws))
    print(live,int(active.sum()),'extra views. Actual vs random',
          [(r['metric'],round(r['actual'],3),round(r['random_mean'],3)) for r in rows
           if r['scheme']=='resolution' and r['metric'] in ('AP_s','AP50','coco_small_hits')],flush=True)
    return rows


def run(base, draws=2000):
    gt = annotation('novel')
    mapping = (V2.parent/'v1/manifests/image_id_map.jsonl').read_bytes()
    expected = read(V2/'manifests/split_rules.json')['parent_checksums_sha256']['manifests/image_id_map.jsonl']
    check(sha256(mapping).hexdigest()==expected, 'scene manifest')
    sources = {v['image_id']:v['source'] for v in map(json.loads,mapping.splitlines())
               if v['exported'] and v['split']=='val'}
    check(set(sources)==set(gt.imgs), 'image sources')
    plan = read(base/'plan.json')['queue']
    bundles = defaultdict(dict)
    profiles = ('combo_align_odds','combo_multi_vote','combo_scene')
    for j in plan:
        if j['profile'] in profiles and (base/j['id']/'audit.json').is_file():
            bundles[j['source']][j['profile']] = j['id']
    results = []
    for src, bundle in bundles.items():
        if set(bundle)==set(profiles):
            results.extend(assess(base, *(bundle[k] for k in profiles), gt, sources, draws))
    check(results, 'no complete live routing comparison')
    table(base/'route_control.csv',results)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('--draws',type=int,default=2000)
    run(**vars(cli.parse_args()))
