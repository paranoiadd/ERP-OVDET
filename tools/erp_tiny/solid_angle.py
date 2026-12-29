"""Supplement pixel AP with fixed angular size and exact ERP rectangle intersection on 2:1 frames."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from math import degrees, pi, sin
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

try:
    from .audit import annotation, check, read, table
    from .paired import calculate, resample
    from .prepare import DEFAULT
except ImportError:
    from audit import annotation, check, read, table
    from paired import calculate, resample
    from prepare import DEFAULT


# Use the standard COCO small interval (area <= 32^2) at 8 coordinate units per degree.
SIDE_DEG = 4.
S = 32./SIDE_DEG
MODES = ('pixel','angular_plane','angular_area','angular_sphere')


def convert_box(box,w,h,mode):
    """Equal-area cylindrical mapping for non-crossing, axis-aligned ERP rectangles."""
    if mode not in MODES or w!=2*h or h<=0:
        raise ValueError('only strict 2:1 images with a known metric are supported')
    x,y,bw,bh = box
    if (not np.isfinite(box).all() or min(bw,bh)<=0 or min(x,y)<-.001
            or x+bw>w+.001 or y+bh>h+.001):
        raise ValueError('outside original image')
    if mode=='pixel':
        return list(box),bw*bh
    f = 360.*S/w
    if mode=='angular_plane':
        return list(box),(bw*f)*(bh*f)
    top,bottom = max(0.,y)*pi/h,min(float(h),y+bh)*pi/h
    left,right = max(0.,x)*f,min(float(w),x+bw)*f
    # y' = (1 - cos(colatitude)) * 180/pi. Stable height at either pole.
    height = 2.*sin((bottom+top)/2.)*sin((bottom-top)/2.)*degrees(1.)*S
    projected = [left,2.*sin(top/2.)**2*degrees(1.)*S,right-left,height]
    check(height>0. and right>left,'vanishing patch')
    area = (right-left)*height
    return (list(box) if mode=='angular_area' else projected),area


class AreaCOCO(COCO):
    """Evaluate ordinary image-plane IoU but use the exact solid angle for both size filters."""
    def __init__(self,mode):
        super().__init__()
        self.size_mode = mode

    def loadRes(self,resFile):
        other = super().loadRes(resFile)
        for record in other.anns.values():
            im = self.imgs[record['image_id']]
            _,record['area'] = convert_box(record['bbox'],im['width'],im['height'],self.size_mode)
        return other


def strict_ground(gt,mode):
    imgs = {k:im for k,im in gt.imgs.items() if im['width']==2*im['height']}
    result = AreaCOCO(mode) if mode in ('angular_plane','angular_area') else COCO()
    records = []
    for a in gt.anns.values():
        i = a['image_id']
        if i not in imgs:
            continue
        check(not a.get('iscrowd',0),'unexpected crowd')
        im = imgs[i]
        box,area = convert_box(a['bbox'],im['width'],im['height'],mode)
        if mode=='pixel':
            area = a['area']
        records.append(dict(a,bbox=box,area=area))
    result.dataset = dict(info={},images=list(imgs.values()),annotations=records,categories=list(gt.cats.values()))
    with redirect_stdout(io.StringIO()):
        result.createIndex()
    return result


def subset(root,key,strict):
    raw = (root/key/'predictions.bbox.json').read_bytes()
    h = sha256(raw).hexdigest()
    check(h==read(root/key/'audit.json')['predictions_sha256']==read(root/key/'done.json')['predictions_sha256'],
          'bad predictions '+key)
    return [r for r in json.loads(raw) if r['image_id'] in strict],h


def transform(rows,gt,mode):
    if mode!='angular_sphere':
        return rows
    out = []
    for r in rows:
        im = gt.imgs[r['image_id']]
        box,_ = convert_box(r['bbox'],im['width'],im['height'],mode)
        out.append(dict(r,bbox=box))
    return out


def evaluate(root,name,gt,mode,rows,h,counts,code):
    folder = root/'solid_angle'
    folder.mkdir(exist_ok=True)
    path = folder/(name+'_'+mode+'.npz')
    mark = sha256((code+mode+h).encode()+counts.tobytes()).hexdigest()
    metrics = ('AP_s','AP50_s','AP50')
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            check(z['identity'].item()==mark,'angular study changed, use a separate output directory')
            return {k:z[k] for k in metrics}
    data = calculate(gt,transform(rows,gt,mode),counts)
    packed = {k:np.nanmean(data[k],axis=0) for k in metrics}
    check(all(x.shape==(len(counts),) and np.isfinite(x).all() for x in packed.values()),'empty draw')
    with path.with_suffix('.partial').open('wb') as f:
        np.savez_compressed(f,identity=mark,**packed)
    path.with_suffix('.partial').replace(path)
    return packed


def run(root,recipe):
    cfg = read(recipe)
    jobs,paired = cfg['jobs'],cfg['pairs']
    check(cfg['degrees']==SIDE_DEG and cfg['draws']==2000 and len(set(jobs))==len(jobs) and
          all(a!=b and a in jobs and b in jobs for a,b in paired),'invalid angular controls')
    original = annotation('novel')
    tests,counts = resample(original,cfg['draws'],'scene')
    gt = {m:strict_ground(original,m) for m in MODES}
    valid = gt['pixel']
    strict = set(valid.imgs)
    mask = np.asarray([i in strict for i in sorted(original.imgs)])
    check(len(strict)==870 and len(valid.anns)==5778 and
          np.array_equal(mask,counts[tests.index('exclude_360datasets')].astype(bool)),
          'the strict subset does not have the expected scenes')
    counts = np.vstack([counts[:1,mask],counts[len(tests):,mask]])
    check(np.all(counts.sum(1)==870),'unexpected resampling unit')
    coverage = []
    selection = {}
    for m,g in gt.items():
        selection[m] = {i for i,a in g.anns.items() if a['area']<=1024}
        cats = {a['category_id'] for a in g.anns.values()}
        for c in [None,*sorted(cats)]:
            chosen = [i for i in selection[m] if c is None or g.anns[i]['category_id']==c]
            anns = [valid.anns[i] for i in chosen]
            high = sum(abs((a['bbox'][1]+a['bbox'][3]*.5)/valid.imgs[a['image_id']]['height']-.5)>=1./6.
                       for a in anns)
            coverage.append(dict(mode=m,category='all' if c is None else g.cats[c]['name'],
                targets=len(chosen),images=len({a['image_id'] for a in anns}),lat30=high,
                classes=len({a['category_id'] for a in anns})))
    check(selection['angular_area']==selection['angular_sphere'] and len(selection['pixel'])==2023,
          'inconsistent populations')
    table(root/'angular_sizes.csv',coverage)
    controls = []
    for tag in cfg['controls']:
        a,ha = subset(root,'v_'+tag+'_band_joint',strict)
        b,hb = subset(root,'y_'+tag+'_band_joint',strict)
        check(a==b,'different predictions on common strict ERP images')
        controls.append(dict(student=tag,images=len(strict),identical_rows=len(a),low_sha256=ha,budget_sha256=hb))
    table(root/'angular_controls.csv',controls)
    code = sha256(b''.join(Path(__file__).with_name(k+'.py').read_bytes()
                         for k in ('audit','solid_angle','paired'))+
                  json.dumps(valid.dataset,sort_keys=True).encode()).hexdigest()
    results,scores = [],{}
    for job in jobs:
        rows,h = subset(root,job,strict)
        for mode in MODES:
            values = evaluate(root,job,gt[mode],mode,rows,h,counts,code)
            scores[job,mode] = values
            results.append(dict(job=job,mode=mode,images=len(strict),targets=len(selection[mode]),
                                **{k:v[0] for k,v in values.items()},predictions_sha256=h,code_sha256=code))
        check(abs(scores[job,'pixel']['AP50'][0]-scores[job,'angular_area']['AP50'][0])<1.e-7 and
              abs(scores[job,'pixel']['AP50'][0]-scores[job,'angular_plane']['AP50'][0])<1.e-7,
              'unexpected all-size change on planar evaluation')
        print(job,*(round(scores[job,m]['AP_s'][0],4) for m in MODES),flush=True)
        table(root/'angular_summary.csv',results)
    diffs = []
    for a,b in paired:
        for mode in MODES:
            for k,v in scores[b,mode].items():
                diff = v-scores[a,mode][k]
                lo,hi = np.percentile(diff[1:],[2.5,97.5])
                diffs.append(dict(reference=a,candidate=b,mode=mode,metric=k,delta=diff[0],low=lo,high=hi))
    table(root/'angular_effects.csv',diffs)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'solid_angle.json')
    run(**vars(cli.parse_args()))
