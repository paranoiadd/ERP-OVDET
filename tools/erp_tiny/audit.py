"""Offline audit. Ground truth is used only here, after each predictor has finished."""
import argparse
from collections import Counter,defaultdict
from contextlib import redirect_stdout
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT=Path(__file__).resolve().parents[2]
V2=ROOT/'data/four_datasets_merge/releases/v2'
PREVIOUS=ROOT/'work_dirs/erp_transfer_gpu3_20261218_1000/standard'
REFERENCE=next(iter(PREVIOUS.glob('runs/_eval/world_full/seed_3407/plain/*/detections.bbox.json')),None)
sys.path.insert(0,str(Path(__file__).resolve().parent))
from geometry import canonical_short

def read(p):
    return json.loads(p.read_bytes())


def save(p,d):
    if isinstance(d,dict):
        d=json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if isinstance(d,str):
        d=d.encode('utf-8')
    tmp=p.with_suffix(p.suffix+'.write')
    tmp.write_bytes(d)
    tmp.replace(p)


def check(test,message):
    if not test:
        raise ValueError(message)


def table(path,rows):
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    save(path,out.getvalue().encode('utf-8-sig'))


def annotation(name):
    with redirect_stdout(io.StringIO()):
        coco=COCO(str(V2/'annotations'/('val_'+name+'.json')))
    coco.dataset.setdefault('info',{})
    check(len(coco.imgs)==1228,'validation images')
    return coco


def masks(gt):
    groups=defaultdict(list)
    ids=sorted(gt.anns)
    imap={k:i for i,k in enumerate(sorted(gt.imgs))}
    img=np.zeros(len(ids),dtype=int)
    cohorts=read(V2/'manifests/split_rules.json')['cohorts']
    lookup={k:n for n,values in cohorts.items() for k in values}
    for i,g in enumerate(ids):
        a=gt.anns[g]
        image=gt.imgs[a['image_id']]
        img[i]=imap[image['id']]
        x,y,bw,bh=a['bbox']
        w,h=image['width'],image['height']
        short=canonical_short([[x,y,x+bw,y+bh]],w,h)[0]
        groups['all'].append(i)
        if short<32:
            groups['lt32'].append(i)
        if short<16:
            groups['lt16'].append(i)
        group='u8' if short<8 else '8to16' if short<16 else '16to32' if short<32 else 'ge32'
        groups[group].append(i)
        if a['area']<=32**2:
            groups['coco_small'].append(i)
        if short<16 or short>=32:
            groups[group+'_'+('band' if abs((y+bh/2)/h-.5)<.225 else 'outside')].append(i)
        if short<32:
            groups['lt32_'+('band' if abs((y+bh/2)/h-.5)<.225 else 'outside')].append(i)
        groups[lookup[a['category_id']]].append(i)
        if w==2*h:
            # Reproduce the previous release's float arithmetic, including a 0.95 boundary tie.
            cx=(x+.5*bw)/w
            side=min(cx,1-cx)<=.05
            for key in ['erp','edge' if side else 'interior']:
                groups[key].append(i)
                if short<32:
                    groups['lt32_'+key].append(i)
        else:
            groups['other'].append(i)
    check([len(groups[k]) for k in ['all','lt16','lt32','edge']]==[6403,2311,3796,381],'scale rules')
    return ids,img,{k:np.array(groups[k],dtype=int) for k in groups}


def coverage(gt,ids,results):
    indices={k:i for i,k in enumerate(ids)}
    res=np.zeros(len(ids))
    boxes=defaultdict(list)
    for p in results:
        boxes[p['image_id']].append(p['bbox'])
    for i,pred in boxes.items():
        target=gt.imgToAnns[i]
        if not target:
            continue
        a=np.array([a['bbox'] for a in target])
        b=np.asarray(pred)
        low=np.maximum(a[:,None,:2],b[None,:,:2])
        high=np.minimum((a[:,:2]+a[:,2:])[:,None,:],(b[:,:2]+b[:,2:])[None,:,:])
        inter=np.maximum(0,high-low).prod(-1)
        iou=inter/np.maximum(1e-12,(a[:,2]*a[:,3])[:,None]+(b[:,2]*b[:,3])[None,:]-inter)
        res[[indices[r['id']] for r in target]]=iou.max(1)
    return res


def evaluate(gt,predictions):
    cat=sorted({a['category_id'] for a in gt.anns.values() if not a.get('iscrowd')})
    valid=set(cat)
    # COCO.loadRes annotates each dict with id, area, segmentation and iscrowd.
    # A later replay may reuse an unmodified detection in more than one policy.
    boxes=[dict(p) for p in predictions if p['category_id'] in valid]
    check(boxes,'no boxes to evaluate')
    with redirect_stdout(io.StringIO()):
        ev=COCOeval(gt,gt.loadRes(boxes),'bbox')
        ev.params.catIds=cat
        ev.params.maxDets=[100]
        ev.evaluate()
        ev.accumulate()
    p=ev.eval['precision'][:,:,:,:,0]
    r=ev.eval['recall'][:,:,:,0]
    def metric(arr):
        ok=arr[arr>=0]
        return float(ok.mean()*100) if len(ok)>0 else None
    scores=dict(AP50=metric(p[0,:,:,0]),AP=metric(p[:,:,:,0]),AP75=metric(p[5,:,:,0]),
                AP_s=metric(p[:,:,:,1]),AP_m=metric(p[:,:,:,2]),AP_l=metric(p[:,:,:,3]),
                AP50_s=metric(p[0,:,:,1]),AR_s=metric(r[:,:,1]),AR50_s=metric(r[0,:,1]))
    details={gt.cats[k]['name']:dict(AP50=metric(p[0,:,i,0]),AP=metric(p[:,:,i,0]),
               AP_s=metric(p[:,:,i,1]),AP50_s=metric(p[0,:,i,1])) for i,k in enumerate(cat)}
    return scores,details,ev


def validate_rows(gt,rows):
    counts=Counter(r['image_id'] for r in rows)
    check(counts and max(counts.values())<=100 and set(counts)<=set(gt.imgs),'COCO output budget')
    check(all(r['category_id'] in gt.cats and 0<=r['score']<=1 for r in rows),'bad labels or scores')
    b=np.array([r['bbox'] for r in rows])
    size=np.array([(gt.imgs[r['image_id']]['width'],gt.imgs[r['image_id']]['height']) for r in rows])
    check(np.isfinite(b).all() and (b>=-.002).all() and (b[:,:2]+b[:,2:]<=size+.005).all(),'invalid boxes')


def interval(hit,reference,img,groups,draws=2000):
    # Cluster on images. The reference and candidate always share a bootstrap draw.
    rng=np.random.default_rng(3407)
    subset=['all','lt16','lt32','coco_small','lt32_edge','lt32_outside','ge32']
    den=np.array([np.bincount(img[groups[k]],minlength=1228) for k in subset]).T
    dif=np.array([np.bincount(img[groups[k]],weights=(hit-reference)[groups[k]],minlength=1228) for k in subset]).T
    ratios=[]
    for i in range(0,draws,100):
        n=min(100,draws-i)
        v=rng.multinomial(1228,np.full(1228,1/1228),size=n).astype(float)
        cnt=v@den
        ratios.append(np.divide(100*(v@dif),cnt,out=np.full(cnt.shape,np.nan),where=cnt>0))
    limits=np.nanpercentile(np.concatenate(ratios,axis=0),[2.5,97.5],axis=0)
    return {k:list(pair) for k,pair in zip(subset,limits.T)}


def one(base,folder,path,meta,expected=None):
    gt=annotation('novel')
    ids,img,slices=masks(gt)
    raw=path.read_bytes()
    if path.suffix=='.gz':
        raw=gzip.decompress(raw)
    digest=sha256(raw).hexdigest()
    if meta.get('predictions_sha256'):
        check(meta['predictions_sha256']==digest,'predictions digest')
    detections=json.loads(raw)
    validate_rows(gt,detections)
    sn,classes,ev=evaluate(gt,detections)
    check(len(classes)==18,'novel label count')
    by_id={}
    for item in ev.evalImgs:
        if item is None or item['aRng'][1]!=ev.params.areaRng[0][1] or item['aRng'][0]!=0:
            continue
        for j,k in enumerate(item['gtIds']):
            check(k not in by_id and not item['gtIgnore'][j],'invalid annotation')
            by_id[k]=item['gtMatches'][[0,5],j]>0
    matches=np.array([by_id[k] for k in ids],float)
    overlaps=coverage(gt,ids,detections)
    check(np.all((overlaps>=.5-1e-9)>=matches[:,0]),'invalid matches')
    del ev
    sb,_,_=evaluate(annotation('base'),detections)
    scores={'Novel_'+k:v for k,v in sn.items()}
    scores.update({'Base_'+k:v for k,v in sb.items()})
    if expected:
        for k,v in expected.items():
            if '/bbox_mAP' in k:
                name=k.replace('/bbox_mAP','_AP').replace('_AP_50','_AP50').replace('_AP_75','_AP75')
                check(abs(scores[name]-v*100)<=.05001,f'log does not agree {name} {scores[name]} {v}')
    ref=base/'reference'/'per_gt.npz'
    comparison={}
    if folder.name!='reference' and ref.exists():
        with np.load(ref) as f:
            check(np.array_equal(f['ids'],ids),'reference annotations')
            old=f['matches'][:,0]
        comparison=interval(matches[:,0],old,img,slices)
    dimensions={}
    for name,ix in slices.items():
        item={'gt':len(ix),'images':len(set(img[ix])),'cover50':float(np.mean(overlaps[ix]>=.5)*100),
              'match50':float(np.mean(matches[ix,0])*100),'match75':float(np.mean(matches[ix,1])*100)}
        if name in comparison:
            item['delta_pp']=float((matches[ix,0]-old[ix]).mean()*100)
            item['interval']=comparison[name]
        dimensions[name]=item
    cohorts=read(V2/'manifests/split_rules.json')['cohorts']
    for group,keys in cohorts.items():
        scores[group+'_AP50']=float(np.mean([classes[gt.cats[k]['name']]['AP50'] for k in keys]))
    output=dict(name=folder.name,scores=scores,classes=classes,slices=dimensions,boxes=len(detections),
                predictions_sha256=digest,source=meta.get('input_sha256'),job=meta.get('job'),
                runtime_s=meta.get('runtime'),peak_mib=meta.get('peak_mib'))
    np.savez_compressed(folder/'per_gt.npz',ids=ids,matches=matches,overlaps=overlaps)
    save(folder/'audit.json',output)
    print(folder.name,','.join(str(round(scores[k],3)) for k in ['Novel_AP50','Novel_AP_s','Novel_AP50_s','Base_AP50']),
          'lt16/lt32',*(round(dimensions[k]['match50'],2) for k in ['lt16','lt32']),flush=True)
    return output


def collect(base,only=None,force=False):
    ref=base/'reference'
    ref.mkdir(exist_ok=True)
    if not (ref/'audit.json').exists() or force and only=='reference':
        data=read(PREVIOUS/'verified_eval.json')
        a=one(base,ref,REFERENCE,dict(input_sha256=data['checkpoint_sha256'],
              predictions_sha256=read(PREVIOUS/'paired.json')['final_predictions']),data['row']['metrics'])
        check(abs(a['scores']['Novel_AP50']-27.129)<.00051,'original reference')
    keys=[j['id'] for j in read(base/'plan.json')['queue']]
    extra=sorted(k.parent.name for k in base.glob('*/done.json') if k.parent.name not in keys)
    for key in keys+extra:
        folder=base/key
        if (only and only!=key) or not (folder/'done.json').is_file():
            continue
        meta=read(folder/'done.json')
        if not (folder/'predictions.bbox.json').is_file():
            continue
        if (folder/'audit.json').is_file() and not force:
            continue
        one(base,folder,folder/'predictions.bbox.json',meta,meta.get('scores'))
    rows=[]
    for key in ['reference']+keys+extra:
        f=base/key/'audit.json'
        if not f.exists():
            continue
        d=read(f)
        row=dict(job=key)
        for k,v in d['scores'].items():
            row[k]=round(v,5)
        for name in ['lt16','lt32','u8','8to16','16to32','ge32','lt32_edge','lt32_outside','coco_small','all']:
            for field in ('cover50','match50','match75'):
                row[name+'_'+field]=round(d['slices'][name][field],5)
        row.update(predictions=d['boxes'],runtime_s=d['runtime_s'],peak_mib=d['peak_mib'],sha256=d['predictions_sha256'])
        rows.append(row)
    table(base/'metrics.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--only')
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    collect(args.directory,args.only,args.force)
