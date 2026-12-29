"""Measure equal-area strip budgets and geometric coverage independently of predictions."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .audit import V2, read, table, check
    from .horizon import PROFILES as STRIPS, layout, Strip
    from .geometry import Window, canonical_short
except ImportError:
    from audit import V2, read, table, check
    from horizon import PROFILES as STRIPS, layout, Strip
    from geometry import Window, canonical_short


def full(width, height, zoom):
    scale = zoom*min(1333/width,800/height)
    return Strip(Window(0,0,width,height,width,height,False),
                 int(width*scale+.5), int(height*scale+.5))


def in_frame(boxes, strip):
    """Return the same artificial-edge test as inference, and the projected short side."""
    roi = strip.roi
    local = boxes.copy()
    local[:,[1,3]] -= roi.y
    _, inside = roi.restore(local, margin=2/strip.scale[1])
    short = ((local[:,2:]-local[:,:2])*strip.scale).min(1)
    return inside, short


def total_pixels(sizes):
    # A single validation pass exceeds 32-bit totals on Windows NumPy.
    pixels, padded = np.sum(sizes,axis=0,dtype=np.int64)
    check(0<pixels<=padded and padded>=len(sizes), 'invalid pixel budget')
    return int(pixels),int(padded)


def describe(split, records, digest):
    images = records['images']
    anns = defaultdict(list)
    for row in records['annotations']:
        if not row.get('ignore',False) and not row.get('iscrowd',False):
            x,y,w,h = row['bbox']
            anns[row['image_id']].append((x,y,x+w,y+h,row['area']))
    profiles = ('combo30', *STRIPS)
    sizes = defaultdict(list)
    seen = defaultdict(list)
    scaled = defaultdict(list)
    areas, native = [],[]
    for im in images:
        w, h = im['width'], im['height']
        data = np.asarray(anns[im['id']],dtype=float).reshape(-1,5)
        boxes = data[:,:4]
        areas.extend(data[:,4])
        native.extend(canonical_short(boxes,w,h))
        for profile in profiles:
            strip = full(w,h,3) if profile=='combo30' else layout(w,h,profile)
            sizes[profile].append((strip.width*strip.height, strip.padded_pixels))
            inside, short = in_frame(boxes,strip)
            seen[profile].extend(inside)
            scaled[profile].extend(short)
    native, areas = np.array(native),np.array(areas)
    groups = dict(all=native>0, coco_small=areas<=1024, lt16=native<16, u8=native<8)
    reference = total_pixels(sizes['combo30'])
    results = []
    for key in profiles:
        pixels,padded = total_pixels(sizes[key])
        intact, side = np.asarray(seen[key]), np.asarray(scaled[key])
        if key=='combo30':
            check(intact.all(), 'invalid uncropped annotation')
        for name,mask in groups.items():
            ok = mask & intact
            results.append(dict(split=split, profile=key, group=name, images=len(images),
                                pixels=int(pixels), padded_pixels=int(padded),
                                raw_ratio=pixels/reference[0], padded_ratio=padded/reference[1],
                                boxes=int(mask.sum()), intact=int(ok.sum()),
                                intact_pct=100*float(ok.sum())/mask.sum(),
                                intact_ge16=int((ok & (side>=16)).sum()),
                                intact_ge32=int((ok & (side>=32)).sum()),
                                input_sha256=digest))
    return results


def run(base):
    rows = []
    for phase in ('train_base','val_novel'):
        path = V2 / ('annotations/'+phase+'.json')
        records = read(path)
        check(len(records['images'])==(2865 if phase=='train_base' else 1228), 'unexpected image split')
        rows.extend(describe(phase,records,sha256(path.read_bytes()).hexdigest()))
    for row in rows:
        if row['group']=='lt16':
            print(row['split'],row['profile'],round(row['padded_ratio'],4),
                  row['intact'],'/',row['boxes'],row['intact_ge32'])
    table(base/'horizon_budget.csv', rows)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    run(cli.parse_args().base)
