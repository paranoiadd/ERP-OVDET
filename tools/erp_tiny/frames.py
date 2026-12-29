"""Recover images omitted from detection solely because the Base vocabulary is empty."""
from hashlib import sha256
import json
from pathlib import Path


def supported_ids(train, teacher, novel_ids, scales, selection):
    """Require at least one usable teacher target at every configured training size."""
    raw = Path(train).read_bytes()
    dataset = json.loads(raw)
    predictions = json.loads(Path(teacher).read_bytes())
    if (predictions['info'].get('train_sha256') != sha256(raw).hexdigest()
            or dataset['images'] != predictions['images']
            or dataset['categories'] != predictions['categories']):
        raise ValueError('teacher file must match the training annotations')
    novel = set(novel_ids)
    if any(row['category_id'] in novel for row in dataset['annotations']):
        raise ValueError('expected Base-only annotations for training')
    if selection.get('require_consensus') or not scales:
        raise ValueError('expected ordinary multiview selection and explicit resize scales')
    annotated = {row['image_id'] for row in dataset['annotations']}
    images = {im['id']: im for im in dataset['images'] if im['id'] not in annotated}
    supported = set()
    for row in predictions['annotations']:
        key = row['image_id']
        if key not in images or key in supported or row['category_id'] not in novel:
            continue
        views = set(row['views'])
        threshold = selection['multi_min' if len(views) >= 2 else 'single_min']
        if row['score'] < threshold:
            continue
        image = images[key]
        w, h = image['width'], image['height']
        x, y, bw, bh = row['bbox']
        if min(x, y) < -1e-3 or x+bw > w+1e-3 or y+bh > h+1e-3:
            raise ValueError('invalid teacher box')
        if min(bw, bh) <= 0 or bw * bh >= .6 * w * h:
            continue
        def usable(size):
            factor = min(max(size)/max(w, h), min(size)/min(w, h))
            short = min(bw * int(w*factor+.5)/w, bh * int(h*factor+.5)/h)
            return short >= selection['min_side'] + 1e-4
        if all(usable(size) for size in scales):
            supported.add(key)
    return supported
