"""Measure proposal coverage separately from final localization and category decisions."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np

try:
    from .audit import annotation, masks, read, save, table
    from .fusion import intersection
except ImportError:
    from audit import annotation, masks, read, save, table
    from fusion import intersection


def unpack(path,expected):
    if not expected or sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('proposal digest')
    with np.load(path,allow_pickle=False) as z:
        ids,offsets,boxes=z['ids'],z['offsets'],z['boxes']
    if len(set(ids))!=len(ids) or offsets.shape!=(len(ids)+1,) or offsets[0]!=0 or offsets[-1]!=len(boxes):
        raise ValueError('proposal ownership index')
    if np.any(np.diff(offsets)<0) or np.any(np.diff(offsets)>1000) or boxes.shape[1:]!=(5,):
        raise ValueError('proposal shape')
    if not np.isfinite(boxes).all() or not ((boxes[:,4]>=0)&(boxes[:,4]<=1)).all():
        raise ValueError('proposal values')
    rows={}
    for i,key in enumerate(ids):
        a=boxes[offsets[i]:offsets[i+1]]
        rows[int(key)]=a[np.argsort(-a[:,4],kind='stable')]
    return rows


def top_overlap(gt,proposals,limits=(100,300,1000)):
    result=np.zeros((len(gt),len(limits)),dtype=np.float64)
    if len(gt) and len(proposals):
        ious=intersection(np.asarray(gt,dtype=np.float64),proposals[:,:4])
        for i,k in enumerate(limits):
            result[:,i]=np.max(ious[:,:k],axis=1)
    return result


def diagnose(folder):
    record=read(folder/'done.json')
    if sha256((folder/'predictions.bbox.json').read_bytes()).hexdigest()!=record['predictions_sha256']:
        raise ValueError('unexpected final predictions')
    prop=unpack(folder/'proposals.npz',record.get('proposals_sha256'))
    gt=annotation('novel')
    ids,img,slices=masks(gt)
    if set(prop)!=set(gt.imgs):
        raise ValueError('complete image coverage required')
    by_image=defaultdict(list)
    xyxy=[]
    for k in ids:
        a=gt.anns[k]
        by_image[a['image_id']].append(len(xyxy))
        x,y,w,h=a['bbox']
        xyxy.append([x,y,x+w,y+h])
    xyxy=np.asarray(xyxy)
    values=np.zeros((len(ids),3))
    for key,ix in by_image.items():
        values[ix]=top_overlap(xyxy[ix],prop[key])
    with np.load(folder/'per_gt.npz') as result:
        if not np.array_equal(ids,result['ids']):
            raise ValueError('inconsistent annotations')
        final=result['overlaps']>=.50
        hit=result['matches'][:,0].astype(bool)
    out={}
    def pct(b):
        return round(b.mean()*100,5)
    for name,idx in slices.items():
        ranked=values[idx,:]>=.50
        strong=ranked[:,-1]
        local=final[idx]
        matched=hit[idx]
        out[name]=dict(gt=len(idx),rpn100=pct(ranked[:,0]),rpn300=pct(ranked[:,1]),rpn1000=pct(strong),
                       final_any=pct(local),final_correct=pct(matched),
                       unmatched_rpn=int(np.sum(~strong&~matched)),
                       missed_after_rpn=int(np.sum(strong&~local)),
                       missed_with_box=int(np.sum(local&~matched)),
                       hit_without_rpn50=int(np.sum(~strong&matched)))
    save(folder/'proposals.json',dict(sha256=record['proposals_sha256'],gt_count=len(ids),
                                     min_proposals=min(map(len,prop.values())),max_proposals=max(map(len,prop.values())),
                                     slices=out))
    np.savez_compressed(folder/'proposal_iou.npz',ids=ids,ious=values)
    print(folder.name,'lt16',out['lt16'])


def analyze(root):
    rows=[]
    for job in read(root/'plan.json')['queue']:
        folder=root/job['id']
        if not (folder/'proposals.npz').exists() or not (folder/'audit.json').exists():
            continue
        if not (folder/'proposals.json').is_file():
            diagnose(folder)
        info=read(folder/'proposals.json')
        for name,data in info['slices'].items():
            rows.append(dict(job=folder.name,group=name,**data))
    if rows:
        table(root/'proposal_recall.csv',rows)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('root',type=Path)
    analyze(parser.parse_args().root)
