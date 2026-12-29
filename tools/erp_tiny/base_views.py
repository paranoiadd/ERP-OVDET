"""Collect scale-matched detections on train_base for category-independent calibration."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

try:
    from .consensus import branches
    from .context import TRAIN
    from .scene import TRAIN_SHA
    from .size_policy import SIZES
except ImportError:
    from consensus import branches
    from context import TRAIN
    from scene import TRAIN_SHA
    from size_policy import SIZES


PROFILES = ('base_probe', 'base_views')
TRAIN_IMAGES = TRAIN.parents[2] / 'v1/images/train'


def manifest(probe=False):
    raw = TRAIN.read_bytes()
    if sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError('wrong Base training split')
    data = json.loads(raw)
    images = data['images']
    if len(images) != 2865 or len({im['id'] for im in images}) != 2865:
        raise ValueError('invalid training image list')
    if probe:
        # Test each resolution, including cases with no second pass.
        first = {}
        for im in images:
            first.setdefault((im['width'], im['height']), im)
        images = list(first.values())
    return images


def schedule(images):
    result = []
    for im in images:
        views = ('native', *branches(im['width'], im['height']))
        result.extend((im['id'], tuple(SIZES).index(view)) for view in views)
    return np.asarray(result, dtype=np.int64)


def check_views(images, packed):
    order = schedule(images)
    offsets, rows = packed['offsets'], packed['rows']
    if not np.array_equal(order, packed['order']):
        raise ValueError('incorrect training view order')
    if (offsets.shape != (len(order)+1,) or offsets.dtype.kind not in 'iu' or
            offsets[0] != 0 or offsets[-1] != len(rows) or
            not np.all((np.diff(offsets) >= 0) & (np.diff(offsets) <= 100))):
        raise ValueError('incorrect output lengths')
    if (rows.ndim != 2 or rows.shape[1] != 6 or not np.isfinite(rows).all() or
            np.any((rows[:, 0] < 1) | (rows[:, 0] > 71) | (rows[:, 0] % 1 != 0)) or
            np.any((rows[:, 1] < 0) | (rows[:, 1] > 1)) or
            np.any(rows[:, 4:] <= rows[:, 2:4])):
        raise ValueError('invalid training detections')


def unpack(images, packed):
    check_views(images, packed)
    offsets, rows = packed['offsets'], packed['rows']
    k = 0
    for im in images:
        views = ('native', *branches(im['width'], im['height']))
        local = tuple(rows[offsets[t]:offsets[t+1]].astype(np.float64) for t in range(k, k+len(views)))
        k += len(views)
        yield im, views, local


def pipelines():
    from mmengine.dataset import Compose
    load = Compose([dict(type='LoadImageFromFile', backend_args=None)])
    steps = {}
    for view, size in SIZES.items():
        steps[view] = Compose([
            dict(type='Resize', scale=size, keep_ratio=True),
            dict(type='PackDetInputs', meta_keys=('img_id','img_path','ori_shape','img_shape','scale_factor'))])
    return load, steps


def image(im, load):
    path = TRAIN_IMAGES / im['file_name']
    if path.parent != TRAIN_IMAGES or path.name != im['file_name']:
        raise ValueError('invalid training path')
    item = load(dict(img_id=im['id'], img_path=str(path)))
    if tuple(item['ori_shape'][:2]) != (im['height'], im['width']):
        raise ValueError('train image and manifest disagree')
    return item


def predict(model, item, pipe):
    sample = pipe(item.copy())
    out, = model.test_step(dict(inputs=[sample['inputs']], data_samples=[sample['data_samples']]))
    if out.img_id != item['img_id'] or tuple(out.ori_shape[:2]) != tuple(item['ori_shape'][:2]):
        raise ValueError('wrong training image')
    pred = out.pred_instances.cpu()
    rows = np.column_stack((pred.labels.numpy()+1, pred.scores.float().numpy(),
                            pred.bboxes.float().numpy())).astype(np.float32)
    return rows[(rows[:, 4:] > rows[:, 2:4]).all(1)]


def collect(runner, job, folder):
    import torch
    from worker import dump, stamp
    if job['profile'] not in PROFILES or job['source'] != 'last' or job['action'] != 'infer':
        raise ValueError('expected the fixed reference student')
    probe = job['profile'] == 'base_probe'
    images = manifest(probe)
    load, steps = pipelines()
    runner.call_hook('before_run')
    runner.load_or_resume()
    model = runner.model
    model.eval()
    begin = time.monotonic()
    offsets = [0]
    parts = []
    with torch.no_grad():
        for n, im in enumerate(images, 1):
            item = image(im, load)
            for key in ('native', *branches(im['width'], im['height'])):
                rows = predict(model, item, steps[key])
                parts.append(rows)
                offsets.append(offsets[-1]+len(rows))
            if n == 1 or n % 50 == 0 or n == len(images):
                elapsed = time.monotonic()-begin
                dump(folder/'progress.json', dict(phase='base_views', step=n, stamp=stamp(),
                     elapsed=round(elapsed, 2), forwards=len(parts), peak_mib=round(torch.cuda.max_memory_allocated()/2**20)))
    runner.call_hook('after_run')
    arrays = dict(rows=np.concatenate(parts), order=schedule(images), offsets=np.asarray(offsets, dtype=np.int64))
    check_views(images, arrays)
    if len(arrays['rows']) < len(parts):
        raise RuntimeError('nearly empty prediction cache')
    dest = folder/'base_views.npz'
    with dest.open('xb') as f:
        np.savez_compressed(f, **arrays)
    return dict(train_sha256=TRAIN_SHA, views_sha256=sha256(dest.read_bytes()).hexdigest(),
                train_images=len(images), forward_count=len(parts), boxes=len(arrays['rows']))
