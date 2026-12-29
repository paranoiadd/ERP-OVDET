"""Compare ERP v2 validation boxes with local COCO val2017 at the same detector input budget."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import V2, check, save, table
except ImportError:
    from audit import V2, check, save, table

DIGESTS = {
    'erp': '839f4e9f30ce57bff57a83fd89fb6bc21d49cb01dec7baa67039a72fd884071b',
    'novel': '9c1623c64fe96a3381dec1632e45807b48bd9be17f1dd022d834b3b7b1157050',
    'coco': 'e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f'}


def records(data):
    cats = {r['id']:r['name'] for r in data['categories']}
    images = {r['id']:(r['width'],r['height']) for r in data['images']}
    check(len(images)==len(data['images']) and len(set(cats.values()))==len(cats), 'duplicate entries')
    groups = defaultdict(list)
    for a in data['annotations']:
        if a.get('iscrowd') or a.get('ignore'):
            continue
        w,h = images[a['image_id']]
        x,y,bw,bh = a['bbox']
        check(0<=x<x+bw<=w+.01 and 0<=y<y+bh<=h+.01, 'invalid source box')
        groups[cats[a['category_id']]].append((w,h,x,y,bw,bh,a['image_id']))
    return images, {k:np.asarray(v,float) for k,v in groups.items()}


def sides(rows):
    w,h,x,y,bw,bh,_ = rows.T
    scale = np.minimum(1333./np.maximum(w,h),800./np.minimum(w,h))
    # Keep the long side limit on the long side, including portrait COCO images.
    rw = np.floor(w*scale+.5)
    rh = np.floor(h*scale+.5)
    return bw*rw/w, bh*rh/h


def stats(rows):
    w,h,x,y,bw,bh,image = rows.T
    sw,sh = sides(rows)
    short = np.minimum(sw,sh)
    px = np.minimum(bw,bh)
    cx,cy = (x+bw/2.)/w, (y+bh/2.)/h
    ratio = bw*bh/(w*h)
    def percent(mask):
        return 100.*float(np.mean(mask))
    return dict(
        median_raw=float(np.median(px)), median_input=float(np.median(short)),
        median_area_pct=100.*float(np.median(ratio)),
        raw_box_small_pct=percent(bw*bh<=1024), raw_short_lt16_pct=percent(px<16),
        input_lt8_pct=percent(short<8), input_lt16_pct=percent(short<16),
        input_lt32_pct=percent(short<32), input_shrinks_pct=percent(short<px),
        central45_pct=percent(np.abs(cy-.5)<.225), edge5_pct=percent(np.minimum(cx,1.-cx)<=.05),
        center_x50_pct=percent(np.abs(cx-.5)<.25),
        shape_gate_pct=percent((sw/sh>.25)&(sw/sh<4.)&(ratio>.01)))


def row(source, group, label, boxes, nimages=None):
    return dict(source=source, group=group, category=label, boxes=len(boxes),
                images_with_boxes=len(set(boxes[:, -1])), total_images=nimages or '',
                boxes_per_image=len(boxes)/nimages if nimages else '', **stats(boxes))


def aggregate(source, group, by_class, names, nimages):
    detail = [row(source,group,name,by_class[name],nimages) for name in sorted(names)]
    merged = np.concatenate([by_class[name] for name in sorted(names)])
    pooled = row(source,group,'all_instances',merged,nimages)
    macro = dict(pooled, category='equal_category_weight')
    for k in stats(merged):
        macro[k] = float(np.mean([r[k] for r in detail]))
    return [pooled,macro],detail


def load(path,key):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest()==DIGESTS[key], 'unrecognized '+key+' annotations')
    return json.loads(raw)


def compare(base, planar):
    erp = load(V2/'annotations/val_full.json','erp')
    novel = load(V2/'annotations/val_novel.json','novel')
    coco = load(planar,'coco')
    panoramas, boxes = records(erp)
    images, conventional = records(coco)
    v, targets = records(novel)
    check(v==panoramas and len(v)==1228 and len(images)==5000, 'validation set mismatch')
    check(all(np.array_equal(boxes[k],a) for k,a in targets.items()), 'inconsistent novel labels')
    names = sorted(set(conventional)&set(boxes))
    common = sorted(set(conventional)&set(targets))
    totals, individual = [], []
    info = dict(inputs=DIGESTS, shared=names, shared_novel=common, novel_only=sorted(set(targets)-set(common)))
    for key, raw, files, data in (('erp',erp,panoramas,boxes), ('coco',coco,images,conventional)):
        valid = sum(map(len,data.values()))
        counts = Counter(int(j) for b in data.values() for j in b[:, -1])
        info[key] = dict(images=len(files),active_classes=len(data),valid=valid,
                         skipped=len(raw['annotations'])-valid, two_to_one=sum(w==2*h for w,h in files.values()),
                         portrait=sum(h>w for w,h in files.values()), empty=len(files)-len(counts),
                         median_boxes=float(np.median([counts[k] for k in files])),
                         median_pixels=float(np.median([w*h for w,h in files.values()])))
        for group, selected in (('all',sorted(data)),('shared',names),('shared_novel',common)):
            rows, detail = aggregate(key,group,data,selected,len(files))
            totals.extend(rows)
            if group=='shared':
                individual.extend(detail)
    z = np.concatenate(list(targets.values()))
    size = np.minimum(*sides(z))
    check([len(z),int(sum(size<8)),int(sum(size<16)),int(sum(size<32))]==[6403,757,2311,3796],
          'different ERP evaluation geometry')
    info['novel'] = dict(short_lt8=int(sum(size<8)),short_lt16=int(sum(size<16)),short_lt32=int(sum(size<32)))
    for label, cond in (('novel',np.ones(len(z),bool)),('novel_lt16',size<16),
                        ('novel_strict_erp',z[:,0]==2*z[:,1]),('novel_other',z[:,0]!=2*z[:,1])):
        totals.append(row('erp',label,'all_instances',z[cond]))
    table(base/'dataset_geometry.csv',totals)
    table(base/'shared_categories.csv',individual)
    save(base/'dataset_geometry.json',info)
    print(info)
    for r in totals:
        print(r['source'],r['group'],r['category'],r['boxes'],
              *[round(r[k],3) for k in ('median_raw','median_input','input_lt16_pct','input_lt32_pct',
                                         'central45_pct','shape_gate_pct')])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('--planar',type=Path,required=True,help='Local instances_val2017.json')
    compare(**vars(cli.parse_args()))
