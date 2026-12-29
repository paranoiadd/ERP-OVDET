"""Separate center, extent and area-filter effects. Also test transferring teacher coefficients."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

try:
    from .audit import V2, annotation, check, evaluate, masks, read, table, validate_rows
    from .edge_audit import predictions
    from .edge_infer import MODEL, infer, load
    from .local_result import archive
    from .nested_replay import digest
    from .operating import points, population
    from .prepare import DEFAULT
    from .support import classes
except ImportError:
    from audit import V2, annotation, check, evaluate, masks, read, table, validate_rows
    from edge_audit import predictions
    from edge_infer import MODEL, infer, load
    from local_result import archive
    from nested_replay import digest
    from operating import points, population
    from prepare import DEFAULT
    from support import classes


class FixedDetectionArea(COCO):
    """Only override size filtering for unmatched detections, keeping corrected IoUs."""
    def __init__(self, gt, original):
        self.__dict__.update(gt.__dict__)
        categories = {a['category_id'] for a in gt.anns.values() if not a.get('iscrowd',0)}
        self.old = [r for r in original if r['category_id'] in categories]

    def loadRes(self, rows):
        result = super().loadRes(rows)
        check(len(result.anns)==len(self.old),'misaligned area control')
        for i,original in enumerate(self.old,1):
            r = result.anns[i]
            check(all(r[k]==original[k] for k in ('image_id','category_id','score')),
                  'area control moved a label or score')
            r['area'] = original['bbox'][2]*original['bbox'][3]
        return result


def measure(rows,ref,freeze=False):
    gt = annotation('novel')
    validate_rows(gt,rows)
    if freeze:
        gt = FixedDetectionArea(gt,ref)
    metrics,details,ev = evaluate(gt,rows)
    _,meta,_ = classes(gt)
    common = [k for k,r in meta.items() if r['supported']]
    op = points(*population(gt,ev),np.ones((1,len(gt.imgs)),int),budgets=(.1,.5))
    matched = {}
    for item in ev.evalImgs:
        if item is not None and item['aRng']==ev.params.areaRng[0]:
            for k,idx in enumerate(item['gtIds']):
                matched[idx] = item['gtMatches'][:,k]>0
    ids,_,groups = masks(gt)
    hit = np.stack([matched[k] for k in ids])
    small = hit[groups['coco_small']]
    return dict(AP_s=metrics['AP_s'],AP50_s=metrics['AP50_s'],Novel_AP50=metrics['AP50'],
                Novel_AP=metrics['AP'],AP75=metrics['AP75'],
                common_AP_s=np.mean([details[k]['AP_s'] for k in common]),
                small_hits=int(small[:,0].sum()),small_hits75=int(small[:,5].sum()),
                u8_hits=int(hit[groups['u8'],0].sum()),tp122=op['tp'][0,0],tp614=op['tp'][0,1])


def compare(original,out,novel):
    a,b = [],[]
    check(len(original)==len(out),'changed count')
    for src,dst in zip(original,out):
        check(all(src[k]==dst[k] for k in ('image_id','category_id','score')),'changed label or score')
        if src['category_id'] not in novel:
            check(src==dst,'Base changed')
        else:
            a.append(src['bbox'])
            b.append(dst['bbox'])
    raw,corrected = np.asarray(a),np.asarray(b)
    size = raw[:,2:]
    ratio = corrected[:,2:]/size
    move = (corrected[:,:2]-raw[:,:2])/size+.5*(ratio-1.)
    before = np.prod(size,axis=1)<=1024.
    now = np.prod(corrected[:,2:],axis=1)<=1024.
    return dict(smaller=int(np.count_nonzero(~before & now)),larger=int(np.count_nonzero(before & ~now)),
                dx=float(np.median(move[:,0])),dy=float(np.median(move[:,1])),
                width_ratio=float(np.median(ratio[:,0])),height_ratio=float(np.median(ratio[:,1])))


def close_to(out,target):
    check(len(out)==len(target) and all(all(x[k]==y[k] for k in ('category_id','image_id','score'))
          for x,y in zip(out,target)),'unmatched check')
    diff = np.array([r['bbox'] for r in out])-np.array([r['bbox'] for r in target])
    check(np.max(np.abs(diff))<1.e-7,'standalone edge result differs')
    return float(np.max(np.abs(diff)))


def run(root,recipe,panel,only=None,complete=False,export=()):
    cfg = read(recipe)
    geometry = panel=='geometry'
    jobs = cfg[panel] if geometry else {j:{'student':j} for j in cfg[panel]}
    methods = ('original','both','fixed_area','center','extent') if geometry else (
               'original','student','teacher','teacher_center','teacher_extent')
    check(cfg['model']==MODEL and (not only or set(only)<=set(jobs)) and not (only and complete)
          and set(export)<=set(methods)-{'fixed_area','original'},'unexpected controls')
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('edge_controls','edge_infer','audit','operating')})
    images = read(V2/'annotations/val_full.json')['images']
    model = load(root/'edge_model.json')
    path = root/('edge_'+panel+'.csv')
    cache = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                key = row['job'],row['method']
                check(key[0] in jobs and key[1] in methods and key not in cache and
                      row['code_sha256']==code,'control version mismatch')
                cache[key] = row
    for job in only or jobs:
        target = 'ed_'+job+'_self'
        if geometry and not (root/target/'audit.json').is_file():
            check(not (only or complete),'export detector first')
            continue
        original = predictions(root,job)
        parents = {k:predictions(root,v) if job!=v else original for k,v in jobs[job].items()}
        signature = digest(dict(inputs={k:digest(v) for k,v in parents.items()},before=digest(original)))
        if not geometry:
            check(not read(root/job/'done.json').get('external_teacher',False),'teacher used in transfer')
        for method in methods:
            key = job,method
            if key in cache:
                check(cache[key]['inputs_sha256']==signature,'changed inputs')
                if method not in export:
                    continue
            component = method.split('_')[-1] if method.endswith(('center','extent')) else 'both'
            forced = 'teacher' if method.startswith('teacher') else None
            out = (original if method=='original' else
                   infer(images,original,model,sources=parents,mode=component,transfer=forced))
            changes = compare(original,out,model[0])
            maximum = ''
            if method in ('both','fixed_area','student') and (root/target/'audit.json').exists():
                maximum = close_to(out,predictions(root,target))
            h = digest(out)
            m = measure(out,original,method=='fixed_area')
            if key in cache:
                check(cache[key]['predictions_sha256']==h,'changed correction')
            if method=='fixed_area':
                other = cache[job,'both']
                check(h==other['predictions_sha256'] and all(abs(float(other[k])-m[k])<1e-7
                      for k in ('Novel_AP','AP75','Novel_AP50','small_hits','small_hits75')),
                      'size control affected full-area metric')
            if method in export:
                archive(root,'ec_'+job+'_'+method,job,method,'边界位置与尺寸对照 '+method,out,
                        dict(model=MODEL,code=code,inputs=signature),external='teacher' in parents)
            cache[key] = dict(job=job,method=method,**m,**changes,max_error_px=maximum,inputs_sha256=signature,
                              code_sha256=code,model_sha256=MODEL,predictions_sha256=h)
            table(path,[cache[j,k] for j in jobs for k in methods if (j,k) in cache])
            print(job,method,*(round(m[k],4) for k in ('AP_s','AP50_s','Novel_AP50','Novel_AP','small_hits75')),
                  flush=True)
    check(cache and (not complete or len(cache)==len(jobs)*len(methods)),'missing controls')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'edge_controls.json')
    cli.add_argument('--panel',choices=('geometry','transfer'),default='geometry')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--export',nargs='+',default=())
    run(**vars(cli.parse_args()))
