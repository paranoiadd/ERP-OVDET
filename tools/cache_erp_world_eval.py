"""Cache an external inference expert, reading only val image pixels and train vocabulary."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.build_erp_world_teacher import (
    PROMPTS, RELEASES, ROOT, TRAIN, build_teacher, infer_image, sha256, write_json)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--text-model', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'work_dirs/erp_eval_cache/world_v2_predictions.json')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'{args.output} exists. Choose another --output.')
    args.size = 1280
    args.score = 0.10
    cv2.setNumThreads(1)
    names = [c['name'] for c in json.loads(TRAIN.read_bytes())['categories']]
    prompts = [PROMPTS.get(name, name) for name in names]
    category_ids = list(range(1, len(names) + 1))
    # The detector looks up by file name. No validation annotations or class
    # frequencies are needed, and this cache has no training annotation fields.
    directory = RELEASES / 'v1/images/val'
    images = sorted(p for p in directory.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if not images:
        raise FileNotFoundError(f'No validation images under {directory}')
    info = dict(role='inference_only', teacher='YOLO-World', vocabulary=names, prompts=prompts,
                checkpoint_sha256=sha256(args.checkpoint), config_sha256=sha256(args.config),
                script_sha256=sha256(Path(__file__)),
                inference_sha256=sha256(ROOT / 'tools/build_erp_world_teacher.py'),
                tokenizer={p.name: sha256(p) for p in args.text_model.iterdir()
                           if p.suffix in ('.json', '.txt')},
                size=args.size, score_min=args.score)
    fingerprint = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    cache = ROOT / 'work_dirs/erp_eval_cache' / fingerprint
    model, pipeline = build_teacher(args, prompts)
    start = time.monotonic()
    predictions = {}
    for index, path in enumerate(images, 1):
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        shard = cache / (path.name + '.json')
        result = json.loads(shard.read_bytes()) if shard.exists() else {}
        if result.get('image_sha256') != digest:
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Could not decode {path}')
            rows = infer_image(model, pipeline, image, category_ids, args.score)
            result = dict(image_sha256=digest, shape=list(image.shape[:2]), detections=rows)
            write_json(shard, result)
        predictions[path.name] = result
        if index == 1 or index % 50 == 0:
            print(f'{index}/{len(images)} images, {time.monotonic()-start:.1f}s', flush=True)
    write_json(args.output, dict(info=info, predictions=predictions))
    print(f'{args.output}: {len(predictions)} images, SHA-256 {sha256(args.output)}')


if __name__ == '__main__':
    main()
