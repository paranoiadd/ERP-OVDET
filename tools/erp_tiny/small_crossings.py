"""Count recovered and displaced ground truths by size and scene after freezing each recipe."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import V2, annotation, check, read, table
    from .geometry import canonical_short
    from .fusion import by_image
except ImportError:
    from audit import V2, annotation, check, read, table
    from geometry import canonical_short
    from fusion import by_image


def sources(gt):
    data = (V2.parent/'v1/manifests/image_id_map.jsonl').read_bytes()
    rules = read(V2/'manifests/split_rules.json')
    check(sha256(data).hexdigest()==rules['parent_checksums_sha256']['manifests/image_id_map.jsonl'],
          'unrecognized source map')
    index = {item['image_id']:item for item in map(json.loads,data.splitlines())
             if item['split']=='val' and item['exported']}
    check(sorted(index)==sorted(gt.imgs) and all(gt.imgs[i]['file_name']==index[i]['output_file']
          for i in index),'nonmatching inputs')
    return index


def masks(gt,metadata):
    keys = sorted(gt.anns)
    small,under,source,latitude,classes,edge = [],[],[],[],[],[]
    for key in keys:
        ann = gt.anns[key]
        i = ann['image_id']
        w,h = gt.imgs[i]['width'],gt.imgs[i]['height']
        x,y,bw,bh = ann['bbox']
        small.append(ann['area']<=1024.)
        under.append(canonical_short([[x,y,x+bw,y+bh]],w,h)[0]<8.)
        source.append(metadata[i]['source'])
        latitude.append(abs(((y+.5*bh)/h-.5)*180.) if w==2*h else -1.)
        classes.append(ann['category_id'])
        edge.append(min(x+.5*bw,w-x-.5*bw)/w<=.05)
    small,under,source,latitude,classes,edge = map(np.asarray,(small,under,source,latitude,classes,edge))
    check(small.sum()==2346 and under.sum()==757 and len(keys)==6403,'incorrect evaluation set')
    groups = dict(small=small,u8=under,small_u8=small&under,small_remaining=small&~under,
                  small_exact=small&(latitude>=0),small_nonstandard=small&(latitude<0),
                  small_low=small&(latitude>=0)&(latitude<30.),small_high=small&(latitude>=30.),
                  small_margin=small&edge,small_central=small&~edge)
    for k in sorted(set(source)):
        groups['small_source_'+k] = small&(source==k)
    for k in sorted(set(classes[small])):
        groups['small_class_'+gt.cats[int(k)]['name']] = small&(classes==k)
    return np.array(keys),groups


def distribution(root,gt,novel):
    rows = []
    for key in ('x_teacher','y_frames_band_joint','yb_tight_band_joint','yb_context_band_joint'):
        p = (root/key/'predictions.bbox.json').read_bytes()
        check(read(root/key/'audit.json')['predictions_sha256']==sha256(p).hexdigest(),'output mismatch')
        batches = by_image([r for r in json.loads(p) if r['category_id'] in novel])
        sizes = np.concatenate([canonical_short(r[:,2:],gt.imgs[i]['width'],gt.imgs[i]['height'])
                                for i,r in batches.items()])
        rows.append(dict(job=key,novel=len(sizes),u8=int((sizes<8.).sum()),lt16=int((sizes<16.).sum()),
                         lt32=int((sizes<32.).sum()),images=len(batches),predictions_sha256=sha256(p).hexdigest()))
    return rows


def scenarios():
    for family in ('student','rb_tight','rb_context'):
        for seed in (3407,3408,3409):
            key = family+('' if seed==3407 else '_'+str(seed))
            first = 'ag_'+key+'_bands'
            yield family,seed,'add_views',first,'sc_'+key+'_boxes'
            dual = 'td_'+key+'_bands' if key!='student' else 'ag_dual_bands'
            new = 'td_'+key+'_confident' if key!='student' else 'tc_dual_confident'
            yield family,seed,'restore',dual,new
            yield family,seed,'add_teacher',first,new
    yield 'clip',3407,'restore','ag_clip_dual_bands','tc_clip_confident'


def run(root):
    gt = annotation('novel')
    ids,groups = masks(gt,sources(gt))
    novel = set(read(root/'edge_scene.json')['novel'])
    check(novel=={r['category_id'] for r in gt.anns.values()},'wrong new classes')
    table(root/'prediction_sizes.csv',distribution(root,gt,novel))
    saved,values = [],{}

    def hits(k):
        if k not in values:
            scores = read(root/k/'audit.json')['slices']
            with np.load(root/k/'per_gt.npz',allow_pickle=False) as arr:
                check(np.array_equal(arr['ids'],ids) and np.isin(arr['matches'],[0.,1.]).all(),'wrong GT index')
                value = arr['matches'].astype(bool)
            for name,group in [('coco_small','small'),('u8','u8')]:
                check(np.allclose(value[groups[group]].mean(0)*100.,
                      [scores[name]['match50'],scores[name]['match75']],rtol=0.,atol=1.e-7),'incorrect matches')
            values[k] = value
        return values[k]

    for family,seed,change,ref,candidate in scenarios():
        a,b = hits(ref),hits(candidate)
        for group,mask in groups.items():
            if not mask.any():
                continue
            for q,iou in enumerate((50,75)):
                x,y = a[mask,q],b[mask,q]
                keep,gain,loss = int((x&y).sum()),int((~x&y).sum()),int((x&~y).sum())
                saved.append(dict(family=family,seed=seed,change=change,reference=ref,candidate=candidate,
                    group=group,iou=iou,targets=len(x),reference_hits=int(x.sum()),candidate_hits=int(y.sum()),
                    kept=keep,gained=gain,lost=loss,net=gain-loss,delta_pp=100.*(gain-loss)/len(x)))
    table(root/'small_crossings.csv',saved)
    print(len(saved),'checks across',len(values),'detector outputs')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
