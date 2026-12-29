"""Within-image geometry matching of Base and Novel instances after validation."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from .audit import V2, annotation, check, evaluate, read, save, table
    from .fusion import by_image, intersection
    from .paired import resample
    from .proposal_audit import unpack, top_overlap
except ImportError:
    from audit import V2, annotation, check, evaluate, read, save, table
    from fusion import by_image, intersection
    from paired import resample
    from proposal_audit import unpack, top_overlap


def geometry(anns, width, height):
    boxes = np.array([a['bbox'] for a in anns],float).reshape(-1,4)
    scale = min(1333/width,800/height)
    size = boxes[:,2:]*[int(width*scale+.5)/width,int(height*scale+.5)/height]
    check((size>0).all(),'invalid annotation')
    latitude = (boxes[:,1]+boxes[:,3]*.5)/height
    return np.column_stack((size,latitude))


def assign(base, novel):
    """Maximize the number of pairs first. Then minimize normalized geometry differences."""
    if not len(base) or not len(novel):
        return np.empty((0,2),dtype=int)
    sa, sb = base[:,:2].min(1),novel[:,:2].min(1)
    groups = lambda s: np.searchsorted([8,16,32],s,side='right')
    within = groups(sa)[:,None]==groups(sb)[None,:]
    size = abs(np.log(base[:,None,:2]/novel[None,:,:2]))/np.log(1.5)
    short = abs(np.log(sa[:,None]/sb[None,:]))/np.log(1.25)
    lat = abs(base[:,None,2]-novel[None,:,2])/.10
    valid = within & (size<=1+1e-10).all(2) & (short<=1+1e-10) & (lat<=1+1e-10)
    costs = size.sum(2)+short+lat
    # An invalid edge costs more than all valid costs in any complete assignment.
    costs[~valid] = 5*min(len(base),len(novel))+1
    i,j = linear_sum_assignment(costs)
    return np.column_stack((i,j))[valid[i,j]]


def design(full, left, right):
    rules = read(V2/'manifests/split_rules.json')['metric_ids']
    for label, subset in (('base',left),('novel',right)):
        check(sorted({a['category_id'] for a in subset.anns.values()})==sorted(rules[label]),
              'unexpected metric vocabulary')
        check(subset.imgs==full.imgs and all(full.anns[k]==r for k,r in subset.anns.items()),
              'inconsistent annotations')
    check(not set(left.anns)&set(right.anns), 'duplicate Base and Novel annotation id')
    extra = sorted(set(full.anns)-set(left.anns)-set(right.anns))
    check(all(full.anns[k]['category_id'] not in rules['base']+rules['novel'] for k in extra),
          'missing scored category')
    pairs = []
    for idx, k in enumerate(sorted(full.imgs)):
        im = full.imgs[k]
        base, novel = (sorted(gt.imgToAnns[k],key=lambda r:r['id']) for gt in (left,right))
        if not base or not novel:
            continue
        b,n = (geometry(anns,im['width'],im['height']) for anns in (base,novel))
        for i,j in assign(b,n):
            pairs.append((idx,k,base[i]['id'],novel[j]['id'],
                          base[i]['category_id'],novel[j]['category_id'],*b[i],*n[j]))
    check(pairs and len(set(p[2] for p in pairs))==len(set(p[3] for p in pairs))==len(pairs),
          'reused or missing instances')
    return np.asarray(pairs,float), extra


def matched_ids(gt, rows):
    _,_,ev = evaluate(gt,rows)
    seen = set()
    for item in ev.evalImgs:
        if item is None or list(item['aRng'])!=list(ev.params.areaRng[0]):
            continue
        check(not any(item['gtIgnore']), 'ignored annotation')
        seen.update(k for k,m in zip(item['gtIds'],item['gtMatches'][0]) if m>0)
    return seen


def evidence(gt, indexes, det, matched, proposals):
    """Any output box can cover a GT. Correct-category matches use the COCO one-to-one decisions."""
    loc = defaultdict(list)
    for row, key in enumerate(indexes):
        loc[gt.anns[key]['image_id']].append(row)
    found = np.zeros(len(indexes),bool)
    semantic = found.copy()
    rpn = found.copy()
    for im, group in loc.items():
        raw = [gt.anns[indexes[i]] for i in group]
        boxes = np.array([a['bbox'] for a in raw],float)
        boxes[:,2:] += boxes[:,:2]
        if proposals is not None:
            rpn[group] = top_overlap(boxes,proposals[im],(1000,))[:,0]>=.5
        if im not in det:
            continue
        categories = np.array([a['category_id'] for a in raw])
        same = categories[:,None]==det[im][None,:,0]
        nearby = intersection(boxes,det[im][:,2:])>=.5-1e-9
        found[group] = nearby.any(1)
        semantic[group] = (nearby & same).any(1)
    hit = np.array([k in matched for k in indexes])
    check(np.all(semantic>=hit) and np.all(found>=semantic),'invalid one-to-one assignments')
    out = dict(any_label=found, match50=hit, wrong_labels_only=found&~semantic,
               same_label_unmatched=semantic&~hit, no_overlap=~found)
    if proposals is not None:
        out['rpn1000'] = rpn
    return out


def values(folder, gt, base_gt, pairs):
    meta = read(folder/'done.json')
    raw = (folder/'predictions.bbox.json').read_bytes()
    check(meta['predictions_sha256']==read(folder/'audit.json')['predictions_sha256']
          ==sha256(raw).hexdigest(), 'changed output')
    import json
    rows = json.loads(raw)
    det = by_image(rows)
    matched = matched_ids(base_gt,rows)
    with np.load(folder/'per_gt.npz',allow_pickle=False) as record:
        matched.update(record['ids'][record['matches'][:,0]>0].tolist())
    proposals = None
    if meta.get('proposals_sha256'):
        proposals = unpack(folder/'proposals.npz',meta['proposals_sha256'])
        check(set(proposals)==set(gt.imgs),'incomplete proposal cache')
    base,novel = (evidence(gt,pairs[:,k].astype(int),det,matched,proposals) for k in (2,3))
    if proposals is not None:
        with np.load(folder/'proposal_iou.npz',allow_pickle=False) as rpn:
            by_id = dict(zip(rpn['ids'],rpn['ious'][:,-1]>=.5))
            check(np.array_equal(novel['rpn1000'], [by_id[k] for k in pairs[:,3]]),'wrong RPN identity')
    return base,novel


def paired_change(a,b,old_a,old_b):
    base_gain = np.asarray(a,float)-np.asarray(old_a,float)
    novel_gain = np.asarray(b,float)-np.asarray(old_b,float)
    return np.stack((base_gain,novel_gain,novel_gain-base_gain),axis=1)


def differences(name,control,reference,candidate,groups,pos,denom,counts,offset):
    left, right = candidate
    before_a, before_b = reference
    for group,mask in groups.items():
        ids = pos[mask]
        den = denom[group][offset:]
        for metric in left:
            if metric not in before_a:
                continue
            change = paired_change(left[metric][mask],right[metric][mask],
                                   before_a[metric][mask],before_b[metric][mask])
            totals = np.column_stack([np.bincount(ids,weights=x,minlength=counts.shape[1])
                                      for x in change.T])
            sampled = counts[offset:] @ totals
            rates = 100*sampled[den>0]/den[den>0,None]
            row = dict(job=name,control=control,group=group,metric=metric,pairs=len(ids),draws=len(rates))
            for i,k in enumerate(('base','novel','gap')):
                row[k+'_delta_pp'] = 100*change[:,i].mean()
                row[k+'_low'],row[k+'_high'] = np.percentile(rates[:,i],(2.5,97.5))
            yield row


def run(root,names):
    full,base,novel = map(annotation,('full','base','novel'))
    pairs,extra = design(full,base,novel)
    tests, counts = resample(full,2000,'scene')
    pos = pairs[:,0].astype(int)
    n = counts.shape[1]
    s0 = pairs[:,6:8].min(1)
    s1 = pairs[:,9:11].min(1)
    masks = dict(all=s0>0, u8=s0<8, lt16=s0<16, lt32=s0<32, ge32=s0>=32)
    denom, strata = {},{}
    for group,ix in masks.items():
        ids = pos[ix]
        check(len(ids)>0, 'empty stratum')
        denom[group] = counts @ np.bincount(ids,minlength=n).astype(float)
        strata[group] = dict(pairs=len(ids),images=len(set(ids)),base_categories=len(set(pairs[ix,4])),
            novel_categories=len(set(pairs[ix,5])),median_base_short=float(np.median(s0[ix])),
            median_novel_short=float(np.median(s1[ix])),median_y_gap=float(np.median(abs(pairs[ix,8]-pairs[ix,11]))))
    results,matched,changes = [],{},[]
    check(len(names)==len(set(names)) and len(names)>1,'use a reference followed by distinct jobs')
    for name in names:
        a,b = values(root/name,full,base,pairs)
        matched[name] = (a,b)
        anchors = [names[0]]
        if name in ('t_dense','t_dense_recover','t_micro_focus'):
            anchors.append('t_control')
        if name in ('g_s30','f_dense_focus_vote','f_dense_focus_scene','f_micro_focus'):
            anchors.append('f_dense_focus')
        if name=='r_frames_scene':
            anchors.append('f_dense_focus_scene')
        if name.endswith('_fixed3'):
            src = name[:-7]
            compare = {'e':'n90','i_c':'t_control','i_d':'t_dense','i_r':'t_dense_recover',
                       'w_micro_ref':'t_micro_focus','w_dense_ref':'t_dense_focus'}.get(src,src)
            anchors.extend([compare,'e_fixed3'])
        if name in ('t_micro_focus','t_dense_focus'):
            anchors.append('t_dense')
        for suffix in ('','_scene','_vote','_fixed3'):
            if name=='f_micro_focus'+suffix:
                anchors.append('f_dense_focus'+suffix)
            if name=='f_dense_focus'+suffix:
                anchors.extend(['f_dense'+suffix,'f_focus'+suffix])
            if name in ('f_focus'+suffix,'f_dense'+suffix) and suffix:
                anchors.append('e'+suffix)
        if name.startswith('w_m_') or name.startswith('w_d_'):
            label='micro' if name.startswith('w_m_') else 'dense'
            tail='_fixed3' if name.endswith('_fixed3') else ''
            anchors.append('w_'+label+'_ref_fixed3' if tail else 't_'+label+'_focus')
            anchors.append(name[:4]+'view'+tail)
        if name.startswith('z_focus_'):
            anchors.extend(['f_dense_focus','f_dense_focus_fixed3'])
        if name.startswith('cal_focus_'):
            anchors.append('f_dense_focus_fixed3' if name.endswith('_fix') else 'f_dense_focus_vote')

        for key in dict.fromkeys(anchors):
            if key!=name and key in matched:
                changes.extend(differences(name,key,matched[key],(a,b),masks,pos,denom,counts,len(tests)))
        for group,ix in masks.items():
            ids,den = pos[ix],denom[group]
            for key in a:
                left,right = a[key][ix],b[key][ix]
                diff = right.astype(float)-left.astype(float)
                total = counts @ np.bincount(ids,weights=diff,minlength=n)
                rates = 100*total[len(tests):][den[len(tests):]>0]/den[len(tests):][den[len(tests):]>0]
                results.append(dict(job=name, group=group, metric=key, pairs=len(ids),
                    base_hits=int(left.sum()),novel_hits=int(right.sum()),base_pct=100*left.mean(),
                    novel_pct=100*right.mean(),novel_minus_base_pp=100*diff.mean(),
                    low=np.percentile(rates,2.5),high=np.percentile(rates,97.5),draws=len(rates)))
        print(name,'paired',len(pos),'under 16',int(masks['lt16'].sum()),flush=True)
    inputs = {tag:sha256((V2/'annotations'/('val_'+tag+'.json')).read_bytes()).hexdigest()
              for tag in ('full','base','novel')}
    save(root/'vocabulary_design.json',dict(inputs=inputs,strata=strata,excluded_gt_ids=extra,
         paired_gt_ids=pairs[:,2:4].astype(int).tolist(),scope='same_image_scene_resampling'))
    table(root/'vocabulary_gaps.csv',results)
    table(root/'vocabulary_changes.csv',changes)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('names',nargs='+')
    run(**vars(cli.parse_args()))
