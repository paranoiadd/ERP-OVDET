"""Independently verify the frozen self-only edge model and standard COCO numbers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

try:
    from .audit import V2, check, read, save, table
    from .prepare import DEFAULT
except ImportError:
    from audit import V2, check, read, save, table
    from prepare import DEFAULT


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def splits(root, model, image_bytes):
    folder = V2/'annotations'
    base = read(folder/'train_base.json')
    val = read(folder/'val_full.json')
    targets = read(folder/'val_novel.json')
    rules = read(V2/'manifests/split_rules.json')
    novel = sorted({k for group in rules['cohorts'].values() for k in group})
    check(model['train_sha256']==file_digest(folder/'train_base.json')
          and len(base['annotations'])==51897 and len(base['images'])==2865
          and all(a['category_id'] not in novel for a in base['annotations'])
          and len(val['images'])==1228 and val['images']==targets['images']
          and val['categories']==base['categories']==targets['categories']
          and len(novel)==18 and novel==model['novel']
          and len(targets['annotations'])==6403
          and targets['annotations']==[a for a in val['annotations'] if a['category_id'] in novel],
          'different target split')
    train_teacher = V2.parents[2]/'metadata/erp_v2_world_train.json'
    check(file_digest(train_teacher)==model['teacher_sha256'] and read(train_teacher)['images']==base['images']
          and file_digest(root/'base_views/base_views.npz')==model['observations_sha256']
          and read(root/'base_views/done.json')['input_sha256']==model['student_sha256'],
          'changed training source')
    manifest = V2.parent/'v1/manifests/image_id_map.jsonl'
    check(file_digest(manifest)==rules['parent_checksums_sha256']['manifests/image_id_map.jsonl'],'map drift')
    records = [r for r in map(json.loads,manifest.read_bytes().splitlines()) if r['exported']]
    sets = {}
    for s,dataset in (('train',base),('val',val)):
        rows = {r['image_id']:r for r in records if r['split']==s}
        check(len(rows)==len(dataset['images']) and all(rows[i['id']]['output_file']==i['file_name']
              for i in dataset['images']),'image manifest '+s)
        sets[s] = {name:{r[name] for r in rows.values()} for name in
                   ('image_id','original_sha256','decoded_pixel_sha256','output_file')}
        sets[s]['scene'] = {(r['source'],r['group_id']) for r in rows.values()}
        if image_bytes:
            sets[s]['exported_sha256'] = {file_digest(V2.parent/'v1/images'/s/r['output_file'])
                                          for r in rows.values()}
    counts = {key:len(values & sets['val'][key]) for key,values in sets['train'].items()}
    check(not any(counts.values()),'split overlap '+str(counts))
    proof = dict(train_images=len(base['images']),train_annotations=len(base['annotations']),
                 train_categories=len({a['category_id'] for a in base['annotations']}),
                 train_scenes=len(sets['train']['scene']),validation_images=len(val['images']),
                 validation_scenes=len(sets['val']['scene']),novel_annotations=len(targets['annotations']),
                 novel_categories=novel,overlap=counts,train_sha256=model['train_sha256'],
                 val_sha256=file_digest(folder/'val_full.json'),manifest_sha256=file_digest(manifest))
    save(root/('edge_split_bytes.json' if image_bytes else 'edge_split.json'),proof)
    return val,novel


def self_box(row, image, source, weights):
    """Direct xywh calculation. The original detector score must precede fusion."""
    w,h = image['width'],image['height']
    x,y,a,b = row['bbox']
    resize = min(1333/w,800/h)
    side = min(a*int(w*resize+.5)/w,b*int(h*resize+.5)/h)
    def clamp(value,lo=0.,hi=1.):
        return min(hi,max(lo,value))
    z = clamp(math.log2(side/32.),-5,5)
    p = source['score']
    features = [1.,z,clamp(math.log2(a/b),-5,5),p,clamp((48.-side)/32.),z*p,
                clamp(1.-x/a),clamp(1.-y/b),clamp(1.-(w-x-a)/a),clamp(1.-(h-y-b)/b)]
    shift = [clamp(math.fsum(u*v for u,v in zip(coeff,features)),-.125,.125) for coeff in weights]
    left = clamp(x+shift[0]*a,0.,w)
    top = clamp(y+shift[1]*b,0.,h)
    right = clamp(x+a+shift[2]*a,0.,w)
    bottom = clamp(y+b+shift[3]*b,0.,h)
    check(left<right and top<bottom,'invalid corrected rectangle')
    return [left,top,right-left,bottom-top]


def standard(gt,rows,novel):
    # Use the full validation COCO document and the library's [1,10,100] defaults.
    with redirect_stdout(io.StringIO()):
        result = gt.loadRes([dict(r) for r in rows])
        ev = COCOeval(gt,result,'bbox')
        ev.params.catIds = list(novel)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    check(list(ev.params.maxDets)==[1,10,100],'unexpected maxDets')
    p = ev.eval['precision'][0,:,:,1,-1]
    return dict(AP=100*ev.stats[0], AP50=100*ev.stats[1],AP75=100*ev.stats[2],
                AP_s=100*ev.stats[3],AP50_s=100*p[p>=0].mean())


def predictions(root,name):
    folder = root/name
    path = folder/'predictions.bbox.json'
    check(file_digest(path)==read(folder/'done.json')['predictions_sha256']
          ==read(folder/'audit.json')['predictions_sha256'],'broken archive '+name)
    return read(path)


def verify(root,job,sources,model,images,novel,gt):
    key = 'ed_'+job+'_self'
    before = predictions(root,job)
    after = predictions(root,key)
    check(len(before)==len(after) and max(Counter(r['image_id'] for r in after).values())<=100,
          'budget or count changed')
    parents = defaultdict(list)
    for tag,src in sources.items():
        for r in predictions(root,src):
            if r['category_id'] in novel:
                parents[r['image_id'],r['category_id']].append((tag,r))
    maximum = 0.
    origins = Counter()
    for a,b in zip(before,after):
        check([a[k] for k in ('image_id','category_id','score')]==
              [b[k] for k in ('image_id','category_id','score')],'changed label or score')
        if a['category_id'] not in novel:
            check(a==b,'Base output changed')
            continue
        i,c = a['image_id'],a['category_id']
        candidates = [(tag,r) for tag,r in parents[i,c] if
                      all(abs(x-y)<1.e-7 for x,y in zip(a['bbox'],r['bbox']))]
        check(len(candidates)==1,'coordinates have no unique parent')
        tag,row = candidates[0]
        origins[tag]+=1
        expected = self_box(a,images[i],row,model['models'][tag]['self']['edges'])
        maximum = max(maximum,*(abs(x-y) for x,y in zip(b['bbox'],expected)))
    check(maximum<=1.e-7,'independent edge check failed')
    scores = {}
    for name,preds,prefix in ((job,before,'before_'),(key,after,'after_')):
        expected = read(root/name/'audit.json')['scores']
        actual = standard(gt,preds,novel)
        check(all(abs(expected['Novel_'+k]-v)<1.e-7 for k,v in actual.items()),
              'COCO metric disagreement '+name)
        scores.update({prefix+k:float(v) for k,v in actual.items()})
    print(key,len(after),maximum,origins,round(scores['after_AP'],4),flush=True)
    return dict(job=job,rows=len(after),student=origins['student'],teacher=origins['teacher'],
                max_error_px=maximum,**scores,predictions_sha256=file_digest(root/key/'predictions.bbox.json'))


def run(root,recipe,only=None,complete=False,image_bytes=False):
    spec = read(recipe)
    path = root/'edge_model.json'
    check(spec['model']==file_digest(path),'changed weights')
    model = read(path)
    val,novel = splits(root,model,image_bytes)
    with redirect_stdout(io.StringIO()):
        gt = COCO(str(V2/'annotations/val_full.json'))
    # v2 omits the optional COCO metadata field accessed unconditionally by loadRes.
    gt.dataset.setdefault('info',{})
    images = {i['id']:i for i in val['images']}
    jobs = {k:v for panel in spec['panels'].values() for k,v in panel.items()}
    check(not only or set(only)<=set(jobs),'unexpected input')
    results = []
    for k in only or jobs:
        if not (root/('ed_'+k+'_self')/'audit.json').exists():
            check(not (only or complete),'unavailable '+k)
            continue
        results.append(verify(root,k,jobs[k],model,images,novel,gt))
    check(results,'no edge archives')
    table(root/('edge_validation_subset.csv' if only else 'edge_validation.csv'),results)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'edge_views.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--image-bytes',action='store_true')
    run(**vars(cli.parse_args()))
