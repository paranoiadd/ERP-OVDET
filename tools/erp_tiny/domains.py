"""Separate source-specific results from the global macro AP used for model selection."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import V2, annotation, check, masks, read, table
    from .paired import compute
except ImportError:
    from audit import V2, annotation, check, masks, read, table
    from paired import compute


def partition(gt):
    manifest=(V2.parent/'v1/manifests/image_id_map.jsonl').read_bytes()
    rules=read(V2/'manifests/split_rules.json')
    check(sha256(manifest).hexdigest()==rules['parent_checksums_sha256']['manifests/image_id_map.jsonl'],
          'validation source identity')
    rows=[json.loads(line) for line in manifest.splitlines()]
    source={j['image_id']:j for j in rows if j['exported'] and j['split']=='val'}
    check(set(source)==set(gt.imgs),'validation split')
    groups={}
    for key,image in gt.imgs.items():
        row=source[key]
        check(row['output_file']==image['file_name'],'wrong output name')
        name=row['source']
        res='{}x{}'.format(image['width'],image['height'])
        for group in ['full',name,'resolution_'+res]:
            groups.setdefault(group,[]).append(key)
    order=sorted(gt.imgs)
    names=['full']+sorted(name for name in groups if name!='full')
    counts=np.zeros((len(names),len(order)),np.int32)
    info=[]
    index={k:i for i,k in enumerate(order)}
    for i,group in enumerate(names):
        keys=groups[group]
        counts[i,[index[k] for k in keys]]=1
        scenes=len(set((source[k]['source'],source[k]['group_id']) for k in keys))
        info.append(dict(group=group,scenes=scenes,images=len(keys),
                         labeled=sum(bool(gt.imgToAnns[k]) for k in keys)))
    return info,counts


def report(base,keys):
    gt=annotation('novel')
    ids,img,slices=masks(gt)
    info,counts=partition(gt)
    summary=[]
    for name in keys:
        values=compute(base,name,gt,counts,'domains')
        with np.load(base/name/'per_gt.npz') as z:
            check(np.array_equal(ids,z['ids']),'ground truth ordering')
            hit=z['matches'][:,0]
        for i,group in enumerate(info):
            row=dict(job=name,**group)
            for metric in ('AP50','AP_s','AP50_s'):
                a=values[metric][:,i]
                row[metric+'_classes']=int(np.isfinite(a).sum())
                row[metric]=round(np.nanmean(a),5) if row[metric+'_classes'] else None
            for mask in ('all','coco_small','u8','lt16','lt32','ge32'):
                idx=slices[mask]
                sub=idx[counts[i,img[idx]]>0]
                row[mask+'_gt']=len(sub)
                row[mask+'_hit']=int(hit[sub].sum())
                row[mask+'_pct']=round(100*hit[sub].mean(),5) if len(sub) else None
            summary.append(row)
        by_group={r['group']:r for r in summary if r['job']==name}
        check(sum(r['coco_small_gt'] for k,r in by_group.items() if k.startswith('resolution_'))==2346,
              'incomplete source counts')
        print(name,[(k,round(row['AP_s'],3) if row['AP_s'] is not None else None,
                     row['lt16_hit'],row['lt16_gt']) for k,row in by_group.items()
                    if not k.startswith('resolution_')],flush=True)
    table(base/'slices.csv',summary)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('keys',nargs='+')
    args=parser.parse_args()
    report(args.base,args.keys)
