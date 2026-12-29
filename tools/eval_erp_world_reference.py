"""Measure the cached multiview expert alone under the v2 detection budget."""

import argparse
import json
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.evaluator import Evaluator
from mmdet.models.layers import multiclass_nms
from mmdet.utils import register_all_modules

from tools.erp_ablation import CONFIGS, WORLD_EVAL


def predictions(rows, num_classes, test_cfg):
    if not rows:
        return dict(bboxes=torch.empty(0, 4), scores=torch.empty(0),
                    labels=torch.empty(0, dtype=torch.long))
    boxes = torch.tensor([row['bbox'] for row in rows], dtype=torch.float32)
    boxes[:, 2:] += boxes[:, :2]
    labels = torch.tensor([row['category_id'] - 1 for row in rows])
    if labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError('Prediction has an invalid class ID')
    scores = torch.zeros(len(rows), num_classes + 1)
    scores[torch.arange(len(rows)), labels] = torch.tensor([row['score'] for row in rows])
    # Use all foreground categories. The two evaluators see the same top detections.
    det, labels = multiclass_nms(boxes, scores, test_cfg.score_thr,
                                 test_cfg.nms, test_cfg.max_per_img)
    return dict(bboxes=det[:, :4], scores=det[:, 4], labels=labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=WORLD_EVAL)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f'{args.output} exists. Choose another --output.')
    torch.set_num_threads(2)
    register_all_modules()
    cfg = Config.fromfile(str(CONFIGS / 'world_eval.py'))
    cache = json.loads(args.cache.read_bytes())
    info = cache['info']
    if (info.get('role') != 'inference_only' or info.get('teacher') != 'YOLO-World'
            or info.get('vocabulary') != list(cfg.classes)):
        raise ValueError('Expected the v2 inference expert cache')
    dataset = cfg.test_dataloader.dataset
    images = json.loads((Path(dataset.data_root) / dataset.ann_file).read_bytes())['images']
    if {img['file_name'] for img in images} != set(cache['predictions']):
        raise ValueError('Cache and validation image sets differ')
    evaluator = Evaluator(cfg.test_evaluator)
    evaluator.dataset_meta = cfg.metainfo
    for image in images:
        item = cache['predictions'][image['file_name']]
        shape = (image['height'], image['width'])
        if tuple(item['shape']) != shape:
            raise ValueError(f"Invalid shape for {image['file_name']}")
        result = predictions(item['detections'], len(cfg.classes), cfg.model.test_cfg.rcnn)
        sample = dict(img_id=image['id'], ori_shape=shape, pred_instances=result)
        evaluator.process(data_samples=[sample], data_batch=None)
    metrics = evaluator.evaluate(len(images))
    print(json.dumps(metrics, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(metrics, stream, indent=2)


if __name__ == '__main__':
    main()
