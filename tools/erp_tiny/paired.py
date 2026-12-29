"""Recompute COCO AP with shared image or within-source scene weights."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import V2, REFERENCE, annotation, check, evaluate, read, save, table
except ImportError:
    from audit import V2, REFERENCE, annotation, check, evaluate, read, save, table


THRESHOLDS=np.linspace(0.,1.,101)
METRICS=('AP50','AP50_s','AP_s')


def resample(gt,draws,scope):
    """Keep the full evaluation and sensitivity checks in rows preceding bootstrap samples."""
    order=sorted(gt.imgs)
    rules=read(V2/'manifests/split_rules.json')
    data=(V2.parent/'v1/manifests/image_id_map.jsonl').read_bytes()
    check(sha256(data).hexdigest()==rules['parent_checksums_sha256']['manifests/image_id_map.jsonl'],'image map')
    meta=[json.loads(line) for line in data.splitlines()]
    index={r['image_id']:r for r in meta if r['split']=='val' and r['exported']}
    check(sorted(index)==order and all(gt.imgs[i]['file_name']==index[i]['output_file'] for i in order),'verification map')
    groups=defaultdict(lambda:defaultdict(list))
    for j,k in enumerate(order):
        item=index[k]
        groups[item['source']][item['group_id']].append(j)
    check(sum(map(len,groups.values()))==873,'scene count')
    long=sorted(groups['360datasets'].values(),key=len,reverse=True)
    check(list(map(len,long))==[159,123,76],'sequence identity')
    tests={'full':[],'exclude_4845':[order.index(4845)]}
    tests.update({'exclude_sequence_'+str(len(g)):g for g in long})
    tests['exclude_360datasets']=sum(long,[])
    counts=np.ones((len(tests)+draws,len(order)),np.int32)
    for n,g in enumerate(tests.values()):
        counts[n,g]=0
    rng=np.random.default_rng(3407)
    if scope=='scene':
        for name in sorted(groups):
            sets=groups[name]
            k=len(sets)
            freq=rng.multinomial(k,np.full(k,1/k),size=draws)
            for j,g in enumerate(sorted(sets)):
                counts[len(tests):,sets[g]]=freq[:,j,None]
    elif scope=='image':
        counts[len(tests):]=rng.multinomial(len(order),np.full(len(order),1/len(order)),size=draws)
    else:
        raise KeyError(scope)
    return list(tests),counts


def weighted_ap(npos,ids,hit,scores,draws):
    """101-point interpolated AP. Repeated images retain their original score-tie order."""
    truth=draws@npos
    out=np.zeros(len(draws),float)
    out[truth==0]=np.nan
    if not hit.any():
        return out
    # For a block of identical hits the final copy attains the largest precision.
    # Multiple tied detections on one image can interleave FPs and TPs, so in
    # that rare case explicitly repeat each copy of the complete tie group.
    boundaries=np.r_[0,np.flatnonzero((scores[1:]!=scores[:-1])|(ids[1:]!=ids[:-1]))+1,len(hit)]
    mixed=[(a,b) for a,b in zip(boundaries,boundaries[1:]) if b>a+1 and hit[a:b].any() and not hit[a:b].all()]
    if mixed:
        for j,weight in enumerate(draws):
            n=truth[j]
            if n==0:
                continue
            repeats=weight[ids]
            acts=np.repeat(hit,repeats)
            for a,b in mixed:
                offset=repeats[:a].sum()
                acts[offset:offset+repeats[a]*(b-a)]=np.tile(hit[a:b],repeats[a])
            tp=acts.cumsum(dtype=float)
            p=tp/(np.arange(1,len(tp)+1)+np.spacing(1))
            p=np.maximum.accumulate(p[::-1])[::-1]
            q=np.searchsorted(tp/n,THRESHOLDS,side='left')
            out[j]=100*np.sum(p[q[q<len(p)]])/101
        return out
    pos=np.flatnonzero(hit)
    ids=ids[:pos[-1]+1]
    for offset in range(0,len(draws),96):
        w=draws[offset:offset+96]
        den=truth[offset:offset+96]
        reps=w[:,ids]
        rank=np.cumsum(reps,axis=1,dtype=np.int32)[:,pos]
        tps=np.cumsum(reps[:,pos],axis=1,dtype=np.int32)
        prec=tps/(np.maximum(rank,1)+np.spacing(1))
        prec[reps[:,pos]==0]=0.
        envelope=np.maximum.accumulate(prec[:,::-1],axis=1)[:,::-1]
        last=np.searchsorted(THRESHOLDS,tps/np.maximum(den,1)[:,None],side='right')
        last[tps==0]=0
        result=(np.diff(last,axis=1,prepend=0)*envelope).sum(axis=1)*100/101
        result[den==0]=np.nan
        out[offset:offset+96]=result
    return out


def calculate(gt,rows,draws):
    numeric,classes,ev=evaluate(gt,rows)
    image_to_index={k:i for i,k in enumerate(sorted(gt.imgs))}
    by_key=defaultdict(list)
    for item in ev.evalImgs:
        if item is None:
            continue
        region=ev.params.areaRng.index(item['aRng'])
        if region<=1:
            by_key[item['category_id'],region].append(item)
    result={}
    for region in (0,1):
        matrix=[]
        for category in ev.params.catIds:
            items=by_key[category,region]
            truth=np.zeros(len(gt.imgs),np.int32)
            for d in items:
                truth[image_to_index[d['image_id']]]=np.sum(~d['gtIgnore'].astype(bool))
            if not truth.any():
                continue
            scores=np.concatenate([np.asarray(d['dtScores']) for d in items])
            order=np.argsort(-scores,kind='stable')
            image_ids=np.concatenate([np.full(len(d['dtScores']),image_to_index[d['image_id']],np.int32) for d in items])
            ignore=np.concatenate([d['dtIgnore'] for d in items],axis=1)
            matched=np.concatenate([d['dtMatches'] for d in items],axis=1)>0
            values=[]
            for i in range(1 if region==0 else len(ev.params.iouThrs)):
                sel=order[~ignore[i,order]]
                a=weighted_ap(truth,image_ids[sel],matched[i,sel],scores[sel],draws)
                values.append(a)
            matrix.append(values)
        mat=np.asarray(matrix)
        key='AP50' if region==0 else 'AP50_s'
        result[key]=mat[:,0,:]
        if region==1:
            result['AP_s']=mat.mean(axis=1)
    for k,v in result.items():
        check(abs(v[:,0].mean()-numeric[k])<1e-7,'COCO full-sample mismatch '+k)
    return result


def compute(base,key,gt,counts,scope):
    folder=base/key
    path=REFERENCE if key=='reference' else folder/'predictions.bbox.json'
    cache=folder/f'paired_{scope}_{len(counts)}.npz'
    predhash=read(folder/'audit.json')['predictions_sha256']
    identity=sha256((sha256(Path(__file__).read_bytes()).hexdigest()+predhash).encode('utf8')+counts.tobytes()).hexdigest()
    if cache.is_file():
        with np.load(cache) as z:
            if z['identity'].item()==identity:
                return {k:z[k] for k in METRICS}
    raw=path.read_bytes()
    check(sha256(raw).hexdigest()==predhash,'reviewed predictions')
    values=calculate(gt,json.loads(raw),counts)
    np.savez_compressed(cache,identity=identity,**values)
    return values


def compare(base,reference,keys,scope,draws):
    gt=annotation('novel')
    tests,counts=resample(gt,draws,scope)
    left=compute(base,reference,gt,counts,scope)
    output=base/'comparisons'
    output.mkdir(exist_ok=True)
    for key in keys:
        right=compute(base,key,gt,counts,scope)
        report=dict(reference=reference,candidate=key,scope=scope,draws=draws,seed=3407,metrics={})
        for metric in METRICS:
            a,b=left[metric],right[metric]
            check(a.shape==b.shape and np.array_equal(np.isnan(a),np.isnan(b)),'paired class support')
            values=np.nanmean(b-a,axis=0)
            whole=np.isfinite(a).all(axis=0)
            valid=values[len(tests):]
            complete=valid[whole[len(tests):]]
            details=dict(eligible_classes=len(a),full_support_draws=len(complete),
                reference=float(a[:,0].mean()),candidate=float(b[:,0].mean()),
                delta=float(values[0]),interval=np.percentile(valid,[2.5,97.5]).tolist(),
                full_support_interval=np.percentile(complete,[2.5,97.5]).tolist() if len(complete) else None,
                sensitivity={test:dict(delta=float(values[i]),classes=int(np.isfinite(a[:,i]).sum()))
                             for i,test in enumerate(tests[1:],1)})
            report['metrics'][metric]=details
        dest=output/f'{reference}_vs_{key}_{scope}.json'
        save(dest,report)
        print(key,{k:(round(v['delta'],3),[round(n,3) for n in v['interval']],v['full_support_draws'])
                   for k,v in report['metrics'].items()},flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('base',type=Path)
    ap.add_argument('reference')
    ap.add_argument('keys',nargs='+')
    ap.add_argument('--scope',choices=('image','scene'),default='scene')
    ap.add_argument('--draws',type=int,default=2000)
    compare(**vars(ap.parse_args()))
