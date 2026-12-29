"""Export training-only YOLO-World predictions on panoramas and overlapping crops."""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch

from tools.build_erp_v2_pseudo_boxes import iou, sha256


ROOT = Path(__file__).resolve().parents[1]
RELEASES = ROOT / 'data/four_datasets_merge/releases'
TRAIN = RELEASES / 'v2/annotations/train_base.json'
PROMPTS = {'picture': 'framed picture', 'tv': 'television',
           'warning_line': 'road marking', 'airconditioner': 'air conditioner',
           'paper extraction': 'tissue box', 'extinguisher': 'fire extinguisher'}


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
        json.dump(payload, f, separators=(',', ':'), allow_nan=False)
    Path(f.name).replace(path)


def fuse_views(detections):
    """One vote per view. A second detection in one crop is not corroboration."""
    ranked = sorted(detections, key=lambda item: -item[1])
    while ranked:
        box, score, view = ranked.pop(0)
        votes = {view: (box, score)}
        if ranked:
            overlaps = iou(np.stack([item[0] for item in ranked]), box)
            remaining = []
            for item, overlap in zip(ranked, overlaps):
                if overlap >= 0.55:
                    votes.setdefault(item[2], item[:2])
                else:
                    remaining.append(item)
            ranked = remaining
        boxes, weights = zip(*votes.values())
        x1, y1, x2, y2 = np.average(boxes, axis=0, weights=weights)
        yield dict(bbox=[round(float(v), 3) for v in (x1, y1, x2-x1, y2-y1)],
                   score=round(score, 5), views=sorted(votes))


def build_teacher(args, prompts):
    sys.path.insert(0, str(args.repo.resolve()))
    from mmengine.config import Config
    from mmengine.dataset import Compose
    from mmengine.runner import load_checkpoint
    from mmyolo.registry import MODELS
    from mmyolo.utils import register_all_modules

    register_all_modules()
    cfg = Config.fromfile(str(args.config))
    cfg.model.backbone.text_model.model_name = str(args.text_model.resolve())
    cfg.model.test_cfg.score_thr = args.score
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(args.checkpoint), map_location='cpu', strict=True)
    model.to(args.device).eval()
    model.reparameterize([prompts + [' ']])
    pipeline = Compose([
        dict(type='mmdet.LoadImageFromNDArray'),
        dict(type='YOLOv5KeepRatioResize', scale=(args.size, args.size)),
        dict(type='LetterResize', scale=(args.size, args.size),
             allow_scale_up=False, pad_val=dict(img=114)),
        dict(type='mmdet.PackDetInputs',
             meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                        'scale_factor', 'pad_param')),
    ])
    return model, pipeline


def infer_image(model, pipeline, image, category_ids, score_min):
    height, width = image.shape[:2]
    tile_width = round(width * 0.58)
    views = [('erp', 0, width), ('left', 0, tile_width),
             ('right', width-tile_width, width)]
    grouped = defaultdict(list)
    for view, left, right in views:
        data = pipeline(dict(img=image[:, left:right].copy(), img_id=0))
        batch = dict(inputs=[data['inputs']], data_samples=[data['data_samples']])
        pred = model.test_step(batch)[0].pred_instances.cpu()
        for box, score, label in zip(pred.bboxes.numpy(), pred.scores.tolist(),
                                     pred.labels.tolist()):
            if label >= len(category_ids) or score < score_min:
                continue
            box = box.astype(np.float64)
            box[::2] = box[::2].clip(0, right-left) + left
            box[1::2] = box[1::2].clip(0, height)
            # The full panorama still covers objects truncated by a tile edge.
            if (left > 0 and box[0] <= left+2) or (right < width and box[2] >= right-2):
                continue
            if (box[2:] - box[:2]).min() >= 3:
                grouped[category_ids[label]].append((box, score, view))
    return [dict(category_id=category_id, **row)
            for category_id, items in grouped.items() for row in fuse_views(items)]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True, help='YOLO-World checkout')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--text-model', type=Path, required=True, help='Local HF CLIP model')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--size', type=int, default=1280)
    parser.add_argument('--score', type=float, default=0.10)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'data/metadata/erp_v2_world_train.json')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'{args.output} exists. Choose a new --output.')
    if args.size <= 0 or args.size % 32 or not 0 < args.score < 1:
        parser.error('Use a positive multiple of 32 for --size and 0 < --score < 1.')
    cv2.setNumThreads(1)
    training = json.loads(TRAIN.read_bytes())
    category_ids = [c['id'] for c in training['categories']]
    prompts = [PROMPTS.get(c['name'], c['name']) for c in training['categories']]
    tokenizer = {p.name: sha256(p) for p in args.text_model.iterdir()
                 if p.suffix in ('.json', '.txt')}
    info = dict(teacher='YOLO-World', train_sha256=sha256(TRAIN),
                checkpoint_sha256=sha256(args.checkpoint), config_sha256=sha256(args.config),
                script_sha256=sha256(Path(__file__)), tokenizer=tokenizer, prompts=prompts,
                size=args.size, score_min=args.score, checkpoint=args.checkpoint.name)
    fingerprint = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    cache = ROOT / 'work_dirs/erp_world_cache' / fingerprint
    model, pipeline = build_teacher(args, prompts)
    start = time.monotonic()
    annotations = []
    for index, record in enumerate(training['images'], 1):
        image_id = record['id']
        path = RELEASES / 'v1/images/train' / record['file_name']
        shard = cache / f'{image_id}.json'
        image_bytes = path.read_bytes()
        digest = hashlib.sha256(image_bytes).hexdigest()
        result = json.loads(shard.read_bytes()) if shard.is_file() else {}
        if result.get('image_sha256') != digest:
            image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (record['height'], record['width']):
                raise ValueError(f'Invalid training image: {path}')
            rows = infer_image(model, pipeline, image, category_ids, args.score)
            result = dict(image_sha256=digest, rows=rows)
            write_json(shard, result)
        annotations.extend(dict(image_id=image_id, **row) for row in result['rows'])
        if index == 1 or index % 50 == 0:
            print(f'{index}/{len(training["images"])} images, {len(annotations)} boxes, '
                  f'{time.monotonic()-start:.1f}s', flush=True)
    info['counts'] = dict(Counter(a['category_id'] for a in annotations))
    write_json(args.output, dict(info=info, images=training['images'],
                                categories=training['categories'], annotations=annotations))
    print(f'{args.output}: {len(annotations)} boxes, SHA-256 {sha256(args.output)}')


if __name__ == '__main__':
    main()
