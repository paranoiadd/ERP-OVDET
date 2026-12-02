"""Rebuild class-agnostic train proposals from archived ERP, stereo and cube detections."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


SOURCES = {
    'erp': 'BLIP2/pseudo_captions.json',
    'stereo': 'BLIP2/pseudo_caption.json',
    'cube': 'outputs_six/all_cubemapentities.json',
}
HORIZONTAL = ('front', 'right', 'back', 'left')
SCORE_MIN = 0.7
IOU_THRESHOLD = 0.7
SIDE = 512


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixel_hash(path, undo_left_shift=0):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'))
    if undo_left_shift:
        rgb = np.roll(rgb, undo_left_shift, axis=1)
    height, width = rgb.shape[:2]
    digest = hashlib.sha256(f'{width}x{height}:RGB\0'.encode('ascii'))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def archived_images(stems, source_hashes, index_file, directory=None):
    cached = None
    if index_file.is_file():
        payload = json.loads(index_file.read_bytes())
        cached = payload['pixel_sha256']
        if payload['source_sha256'] != source_hashes or set(cached) != stems:
            raise ValueError('Teacher image index and raw prediction archives differ')
    if directory is not None:
        paths = sorted(p for p in directory.iterdir() if p.is_file() and p.stem in stems)
        if len(paths) != len(stems) or {p.stem for p in paths} != stems:
            raise ValueError('Missing or ambiguous original teacher input images')
        decoded = {p.stem: pixel_hash(p) for p in paths}
        if cached is not None and decoded != cached:
            raise ValueError('Decoded pixels differ from the teacher image index')
        cached = decoded
    if cached is None:
        raise FileNotFoundError(f'{index_file} is missing; supply --teacher-images to rebuild from original pixels')
    matches = defaultdict(list)
    for stem, pixel_id in sorted(cached.items()):
        if len(pixel_id) != 64 or any(ch not in '0123456789abcdef' for ch in pixel_id):
            raise ValueError(f'Invalid teacher input SHA256: {stem}')
        matches[pixel_id].append(stem)
    return matches


def project_edges(boxes, view, face, width, height, shift):
    # Match the 512 px historical view generators, including their different yaw conventions.
    x1, y1, x2, y2 = np.clip(boxes, 0, SIDE - 1).T
    x1, y1, x2, y2 = (v[:, None] for v in (x1, y1, x2, y2))
    t = np.linspace(0, 1, 65)
    xs = x1 + (x2 - x1) * t
    ys = y1 + (y2 - y1) * t
    px = np.concatenate([xs, np.broadcast_to(x2, xs.shape), xs, np.broadcast_to(x1, xs.shape)], axis=1)
    py = np.concatenate([np.broadcast_to(y1, ys.shape), ys, np.broadcast_to(y2, ys.shape), ys], axis=1)
    u, v = 2 * px / (SIDE - 1) - 1, 2 * py / (SIDE - 1) - 1
    if view == 'stereo':
        radius2 = u*u + v*v
        yaw = {'front': 0, 'right': -math.pi/2, 'back': math.pi, 'left': math.pi/2}[face]
        lon = np.arctan2(2*u, 1-radius2) + yaw
        lat = np.arcsin(np.clip(-2*v / (1+radius2), -1, 1))
    else:
        one = np.ones_like(u)
        directions = {
            'front': (u, -v, one), 'back': (-u, -v, -one),
            'left': (-one, -v, -u), 'right': (one, -v, u),
            'top': (u, one, v), 'bottom': (u, -one, -v),
        }
        x, y, z = directions[face]
        lon = np.arctan2(z, x)
        lat = np.arcsin(np.clip(y / np.sqrt(1+u*u+v*v), -1, 1))
    out_x = ((0.5 + lon / (2*math.pi)) * width - shift) % width
    out_y = (0.5 - lat / math.pi) * height
    return np.column_stack((out_x.min(1), out_y.min(1), out_x.max(1), out_y.max(1)))


def candidates(record, view, face, width, height, shift):
    boxes, scores = (record['bboxes'], record['scores']) if isinstance(record, dict) else record
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float)
    if len(boxes) != len(scores) or not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError('Unpaired or non-finite archived proposals')
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError('Invalid archived confidence')
    limit = [width, height, width, height] if view == 'erp' else [SIDE - 1] * 4
    boxes = np.clip(boxes, 0, limit)
    sizes = boxes[:, 2:] - boxes[:, :2]
    keep = (sizes > 0).all(1) & (scores >= SCORE_MIN)
    if view != 'erp':
        keep &= sizes.prod(1) <= SIDE * SIDE / 2
    boxes, scores = boxes[keep], scores[keep]
    if not len(boxes):
        return []
    if view == 'erp':
        lengths = boxes[:, 2] - boxes[:, 0]
        boxes[:, 0] = (boxes[:, 0] - shift) % width
        boxes[:, 2] = boxes[:, 0] + lengths
    else:
        boxes = project_edges(boxes, view, face, width, height, shift)
    sizes = boxes[:, 2:] - boxes[:, :2]
    # A projected region crossing the output seam spans nearly the whole raster.
    # Its ordinary xyxy envelope is unsuitable for BARON's planar region sampler.
    keep = (sizes > 0).all(1) & (sizes[:, 0] <= width/2) & (boxes[:, 2] <= width)
    return [(b, float(s), view) for b, s in zip(boxes[keep], scores[keep])]


def iou(boxes, box):
    wh = (np.minimum(boxes[:, 2:], box[2:]) - np.maximum(boxes[:, :2], box[:2])).clip(0)
    inter = wh.prod(1)
    union = (boxes[:, 2:] - boxes[:, :2]).prod(1) + (box[2:] - box[:2]).prod() - inter
    return inter / union


def fuse(items):
    # First suppress overlapping detections from the same representation. Then
    # average at most one box per representation, weighted by teacher confidence.
    survivors = []
    for view in SOURCES:
        ranked = sorted((item for item in items if item[2] == view), key=lambda item: -item[1])
        boxes = np.asarray([item[0] for item in ranked]).reshape(-1, 4)
        remaining = np.arange(len(ranked))
        while len(remaining):
            first, remaining = remaining[0], remaining[1:]
            survivors.append(ranked[first])
            remaining = remaining[iou(boxes[remaining], boxes[first]) < IOU_THRESHOLD]
    ranked = sorted(survivors, key=lambda item: -item[1])
    fused = []
    while ranked:
        box, score, first_view = ranked.pop(0)
        group = [(box, score, first_view)]
        if ranked:
            overlaps = iou(np.array([item[0] for item in ranked]), box)
            selected = set()
            for view in SOURCES.keys() - {first_view}:
                indices = [i for i, item in enumerate(ranked) if item[2] == view and overlaps[i] >= IOU_THRESHOLD]
                if indices:
                    selected.add(max(indices, key=lambda i: overlaps[i]))
            group.extend(ranked[i] for i in sorted(selected))
            ranked = [item for i, item in enumerate(ranked) if i not in selected]
        result = np.average([item[0] for item in group], axis=0, weights=[item[1] for item in group])
        fused.append((result, score, sorted(item[2] for item in group)))
    return fused


def build(releases, archive, index_file, image_dir):
    files = {key: archive / path for key, path in SOURCES.items()}
    raw = {k: json.loads(p.read_bytes()) for k, p in files.items()}
    stems = set(raw['erp'])
    for view, faces, suffix in [('stereo', HORIZONTAL, '_stereo'), ('cube', (*HORIZONTAL, 'top', 'bottom'), '')]:
        if set(raw[view]) != {stem + '_' + face + suffix for stem in stems for face in faces}:
            raise ValueError(f'{view} does not cover the same teacher inputs')
    manifest = releases / 'v1/manifests/image_id_map.jsonl'
    rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    source_hashes = {SOURCES[k]: sha256(p) for k, p in files.items()}
    matches = archived_images(stems, source_hashes, index_file, image_dir)
    train = releases / 'v2/annotations/train_base.json'
    images = json.loads(train.read_bytes())['images']
    index = {r['image_id']: r for r in rows if r['split'] == 'train' and r['exported']}
    if set(index) != {im['id'] for im in images} or len(index) != len(images):
        raise ValueError('Exported training image sets differ')
    annotations, output_images = [], []
    counts, boxes_per_view = Counter(), Counter()
    for im in sorted(images, key=lambda row: row['id']):
        r = index[im['id']]
        w, h, shift = r['width'], r['height'], r['shift_pixels_left']
        if (im['file_name'], im['width'], im['height']) != (r['output_file'], w, h):
            raise ValueError(f'Image metadata differs: {im["id"]}')
        path = releases / 'v1/images/train' / im['file_name']
        if pixel_hash(path, undo_left_shift=shift) != r['decoded_pixel_sha256']:
            raise ValueError(f'Training image pixels or seam shift differ: {path}')
        aliases = matches[r['decoded_pixel_sha256']]
        record = {k: im[k] for k in ('id', 'file_name', 'width', 'height')}
        record.update(teacher_input_stems=aliases, shift_pixels_left=shift)
        output_images.append(record)
        if not aliases:
            counts['uncovered_images'] += 1
            continue
        counts['covered_images'] += 1
        counts['covered_with_multiple_identical_inputs'] += len(aliases) > 1
        stem = aliases[0]
        items = candidates(raw['erp'][stem], 'erp', None, w, h, shift)
        for view, faces, suffix in [('stereo', HORIZONTAL, '_stereo'), ('cube', (*HORIZONTAL, 'top', 'bottom'), '')]:
            for face in faces:
                record = raw[view][stem + '_' + face + suffix]
                items.extend(candidates(record, view, face, w, h, shift))
        result = fuse(items)
        counts['covered_empty_images'] += not result
        for box, score, views in result:
            x1, y1, x2, y2 = box.tolist()
            annotations.append(dict(image_id=im['id'], bbox=[x1, y1, x2-x1, y2-y1], score=score, views=views))
            boxes_per_view['+'.join(views)] += 1
    return dict(info=dict(source_sha256=source_hashes,
                          train_sha256=sha256(train), manifest_sha256=sha256(manifest),
                          confidence_min=SCORE_MIN, iou_threshold=IOU_THRESHOLD,
                          counts=dict(counts), boxes_by_views=dict(boxes_per_view)),
                images=output_images, annotations=annotations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = Path(__file__).resolve().parents[1] / 'data'
    parser.add_argument('--releases', type=Path, default=data / 'four_datasets_merge/releases')
    parser.add_argument('--archive', type=Path, default=data / 'pseudo_sources', help='Archive root containing three raw teacher JSONs')
    parser.add_argument('--image-index', type=Path, default=data / 'pseudo_sources/teacher_image_index.json')
    parser.add_argument('--teacher-images', type=Path,
                        help='Optional original merged/train_images directory for pixel verification or rebuilding if no index exists')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.releases, args.archive, args.image_index, args.teacher_images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, allow_nan=False, separators=(',', ':'))
    print(json.dumps(result['info'], indent=2))
    print(f"{len(result['images'])} training images, {len(result['annotations'])} boxes")


if __name__ == '__main__':
    main()
