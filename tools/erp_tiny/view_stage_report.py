"""Compare pre-RoI, decoded, post-NMS and truncated coverage for an opt-in view probe."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .audit import evaluate, validate_rows
    from .fusion import by_image
    from .proposals import ViewStageCache
    from .small_crossings import annotation, check, masks, sources, read, table
    from .view_coverage import overlaps
except ImportError:
    from audit import evaluate, validate_rows
    from fusion import by_image
    from proposals import ViewStageCache
    from small_crossings import annotation, check, masks, sources, read, table
    from view_coverage import overlaps


def unpack(arrays):
    views = arrays['views']
    check(views.ndim==2 and views.shape[1]==5 and len(set(map(tuple,views)))==len(views),
          'duplicate view record')
    stages = {}
    for stage in ViewStageCache.stages:
        batch = arrays[stage]
        offsets = arrays[stage+'_offsets']
        check(offsets.shape==(len(views)+1,) and offsets[0]==0 and offsets[-1]==len(batch) and
              (np.diff(offsets)>=0).all() and (np.diff(offsets)<=(100 if stage=='kept' else 1000)).all()
              and batch.shape==(len(batch),6) and np.isfinite(batch).all(),'wrong stage shape')
        stages[stage] = [batch[a:b] for a,b in zip(offsets,offsets[1:])]
    for j,v in enumerate(views):
        check(np.array_equal(stages['kept'][j],stages['wide'][j][:100]),'changed NMS prefix')
        for name in ('rpn','wide'):
            s = stages[name][j][:,4]
            check((np.diff(s)<=1.e-6).all(),'proposal scores must be sorted')
        yield v,{k:values[j][:,[5,4,0,1,2,3]] for k,values in stages.items()}


def trajectory(scores, hit):
    """Partition observations per GT, using the last available supporting evidence.

    A category indicates a stage where support was present. It does not imply
    that an intervention at that stage would produce an additional COCO hit.
    """
    hit = np.asarray(hit, dtype=bool)
    check(hit.ndim == 1 and len(hit) > 0, 'invalid match vector')

    def covered(view, stage, same=False, threshold=.5):
        y = scores[view, stage]
        check(y.shape == (len(hit), 2) and np.isfinite(y).all() and
              (y >= 0).all() and (y <= 1.000001).all() and (y[:, 0] >= y[:, 1]).all(),
              'invalid overlap matrix')
        return y[:, int(same)] >= threshold

    near = covered('union', 'rpn1000', threshold=.25)
    proposal = covered('union', 'rpn1000')
    decoded = covered('union', 'decoded')
    top = covered('union', 'decoded', True)
    wide = covered('union', 'nms1000', True)
    middle = covered('union', 'nms300', True)
    kept = covered('union', 'nms100', True)
    final = covered('merged', 'output', True, threshold=.5-1.e-9)
    check((near >= proposal).all() and (decoded >= top).all() and (wide >= middle).all()
          and (middle >= kept).all() and (final >= hit).all(), 'inconsistent stage supports')
    parts = {}
    left = np.ones(len(hit), dtype=bool)
    for key, support in (
        ('hit', hit), ('same_box_unmatched', final), ('before_merge', kept),
        ('rank101_300', middle), ('rank301_1000', wide),
        ('before_score_nms', top), ('decoded_wrong_top1', decoded),
        ('rpn_only50', proposal), ('rpn_only25', near)):
        parts[key] = left & support
        left = left & ~support
    parts['no_rpn25'] = left
    check(np.all(np.sum(list(parts.values()), axis=0) == 1), 'incomplete path accounting')

    native = covered('native', 'rpn1000')
    magnified = covered('magnified', 'rpn1000')
    check(np.array_equal(native | magnified, proposal), 'unexpected RPN union')
    native_kept = covered('native', 'nms100', True)
    detail_kept = covered('magnified', 'nms100', True)
    check(np.array_equal(native_kept | detail_kept, kept), 'unexpected NMS union')
    pairs = dict(native_vs_detail_rpn=(native, magnified),
                 rpn_vs_decoded=(proposal, decoded), decoded_vs_top1=(decoded, top),
                 top1_vs_multiclass=(top, wide), nms1000_vs_300=(wide, middle),
                 nms300_vs_100=(middle, kept), native_vs_detail_kept=(native_kept, detail_kept),
                 kept_vs_merged=(kept, final), merged_vs_matched=(final, hit))
    return parts, pairs


def trace_tables(groups, scores, hit):
    parts, pairs = trajectory(scores, hit)
    counts, moves = [], []
    for group, mask in groups.items():
        if not mask.any():
            continue
        n = int(mask.sum())
        counts.append(dict(group=group, gt=n, **{k:int(x[mask].sum()) for k,x in parts.items()}))
        for name, (a,b) in pairs.items():
            a,b = a[mask],b[mask]
            moves.append(dict(group=group, transition=name, gt=n, both=int((a & b).sum()),
                              left_only=int((a & ~b).sum()), right_only=int((~a & b).sum()),
                              neither=int((~a & ~b).sum())))
    return counts, moves


def match_output(gt, ids, rows):
    """Use the original all-area COCO evaluation, then slice matches by GT."""
    _, _, ev = evaluate(gt, rows)
    by_id = {}
    for item in ev.evalImgs:
        if item is None or list(item['aRng']) != list(ev.params.areaRng[0]):
            continue
        for j, k in enumerate(item['gtIds']):
            check(k not in by_id and not item['gtIgnore'][j], 'invalid evaluation annotation')
            by_id[k] = item['gtMatches'][0,j] > 0
    check(set(by_id) == set(ids) and np.isclose(ev.params.iouThrs[0], .5), 'invalid COCO match set')
    return np.array([by_id[k] for k in ids], dtype=bool)


def run(root,job,reference):
    folder = root/job
    meta = read(folder/'done.json')
    baseline = read(root/reference/'done.json')
    check(meta['job']['save']=='view_stages' and meta['job']['profile']=='combo_nested_budget_band_joint'
          and all(meta['job'][k]==baseline['job'][k] for k in ('source','profile','seed','config'))
          and baseline['input_sha256']==meta['input_sha256'],'changed diagnostic profile or detector')
    for target,record in [(folder,meta),(root/reference,baseline)]:
        check(sha256((target/'predictions.bbox.json').read_bytes()).hexdigest()==record['predictions_sha256'],
              'wrong exported detections')
    check(meta['predictions_sha256']==baseline['predictions_sha256'],'probe changed final outputs')
    gt = annotation('novel')
    ids,groups = masks(gt,sources(gt))
    positions = defaultdict(list)
    coords,labels = [],[]
    for j,k in enumerate(ids):
        a = gt.anns[k]
        positions[a['image_id']].append(j)
        x,y,w,h = a['bbox']
        coords.append([x,y,x+w,y+h])
        labels.append(a['category_id'])
    coords,labels = np.asarray(coords),np.asarray(labels)
    path = folder/'view_stages.npz'
    check(sha256(path.read_bytes()).hexdigest()==meta['view_stages_sha256'],'invalid probe')
    scores = defaultdict(lambda:np.zeros((len(ids),2)))
    with np.load(path,allow_pickle=False) as arrays:
        views = arrays['views']
        check(len(views)==meta['view_stages']==3402 and len(set(views[:,0]))==1228
              and set(views[views[:,1]<0,0])==set(gt.imgs),'wrong view count')
        for (i,top,_,_,_),stages in unpack(arrays):
            j = positions[i]
            if not j:
                continue
            streams = dict(rpn100=stages['rpn'][:100],rpn300=stages['rpn'][:300],
                           rpn1000=stages['rpn'],decoded=stages['decoded'],
                           nms1000=stages['wide'],nms300=stages['wide'][:300],nms100=stages['kept'])
            for name,det in streams.items():
                value = overlaps(coords[j],labels[j],det)
                for kind in ('native' if top<0 else 'magnified','union'):
                    scores[kind,name][j] = np.maximum(scores[kind,name][j],value)
    output = []
    for (view,name),v in scores.items():
        for group,mask in groups.items():
            if mask.any():
                output.append(dict(view=view,stage=name,group=group,gt=int(mask.sum()),
                           any25=int((v[mask,0]>=.25).sum()),any50=int((v[mask,0]>=.5).sum()),
                           correct50=None if name.startswith('rpn') else int((v[mask,1]>=.5).sum())))
    table(folder/'view_stage_counts.csv',output)
    rows = read(folder/'predictions.bbox.json')
    validate_rows(gt,rows)
    final = by_image(rows)
    for i,j in positions.items():
        det = final.get(i, np.empty((0,6)))
        scores['merged','output'][j] = overlaps(coords[j],labels[j],det)
    hit = match_output(gt,ids,rows)
    counts,moves = trace_tables(groups,scores,hit)
    table(folder/'view_stage_paths.csv',counts)
    table(folder/'view_stage_transitions.csv',moves)
    print(len(output),'coverage cells,',len(counts),'groups,',len(moves),'transitions')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--job',default='probe_rb_context_stages')
    cli.add_argument('--reference',default='yb_context_band_joint')
    run(**vars(cli.parse_args()))
