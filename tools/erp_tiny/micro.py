"""Magnification consensus for tiny train-only proposals in a panorama."""
from collections import Counter

try:
    from .geometry import Window, canonical_short
except ImportError:
    from geometry import Window, canonical_short


# At least a quarter window of overlap in the more magnified pass.
LAYOUT = ((4, 5, .45), (6, 8, 1./3.))
TAGS = {'z'+str(z) for z, _, _ in LAYOUT}


def windows(width, height):
    wrap = width == 2*height
    for zoom, count, fraction in LAYOUT:
        w, h = round(width/zoom), round(height*fraction)
        top = (height-h)//2
        for i in range(count):
            if wrap:
                # The high-resolution centers are out of phase with the first sweep.
                shift = .5 if zoom == 4 else .25
                left = round((i+shift)*width/count-w/2.)
            else:
                left = round(i*(width-w)/(count-1))
            yield 'z'+str(zoom), Window(left, top, w, h, width, height, wrap)


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    overlap = max(0., min(x+w, u+s)-max(x,u))*max(0., min(y+h, v+t)-max(y,v))
    return overlap/max(1.e-8, w*h+s*t-overlap)


def positive(row):
    return row['score'] >= (.18 if len(set(row['views'])) >= 2 else .35)


def augment(image, old, candidates):
    """A new target needs two distinct zooms, or support from an existing weak teacher box."""
    w, h = image['width'], image['height']
    output = [dict(r) for r in old]
    counts = Counter()
    for r in sorted(candidates, key=lambda b: -b['score']):
        x, y, bw, bh = r['bbox']
        z = set(r['views'])
        if not z or not z <= TAGS:
            raise ValueError('unexpected high-resolution views')
        short = canonical_short([[x, y, x+bw, y+bh]], w, h)[0]
        if not 2 <= short < 24:
            counts['size'] += 1
            continue
        same = [(iou(r['bbox'], t['bbox']), idx) for idx, t in enumerate(output)
                if r['category_id'] == t['category_id']]
        overlap, idx = max(same, default=(0., -1))
        if any(o >= .5 and positive(output[i]) for o, i in same):
            counts['existing'] += 1
            continue
        if any(positive(t) and t['category_id'] != r['category_id'] and
               iou(r['bbox'], t['bbox']) >= .55 for t in output):
            counts['conflict'] += 1
            continue
        corroborated = overlap >= .55
        score = float(r['score'])
        if corroborated:
            score = max(score, output[idx]['score'])
            z.update(output[idx]['views'])
        if len(z) < 2 or score < .18:
            counts['insufficient'] += 1
            continue
        row = dict(r, image_id=image['id'], views=sorted(z), score=score)
        if overlap >= .5:
            output[idx] = row
            counts['promoted'] += 1
        else:
            output.append(row)
            counts['new'] += 1
        counts['both_zoom' if TAGS <= z else 'old_support'] += 1
    return output, counts
