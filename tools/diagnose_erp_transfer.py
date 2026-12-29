"""Separate proposal recall and GT-box classification in a frozen ERP detector."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.model import revert_sync_batchnorm
from mmengine.runner import load_checkpoint
from mmdet.registry import DATASETS, MODELS
from mmdet.structures.bbox import bbox2roi, bbox_overlaps
from mmdet.utils import register_all_modules

import ovdet  # noqa: F401
from tools.erp_ablation import CONFIGS, GROUPS


def box_metrics(boxes, labels, proposals, scores):
    """Return per-instance indicators. The class column after all foregrounds is BG."""
    overlaps = bbox_overlaps(boxes, proposals)
    metrics = {}
    for k in (100, 300, 1000):
        metrics[f'rpn_{k}'] = (overlaps[:, :k] >= 0.5).any(dim=1)
    metrics['foreground_correct'] = scores[:, :-1].argmax(1) == labels
    metrics['including_bg_correct'] = scores.argmax(1) == labels
    metrics['background_over_half'] = scores[:, -1] > .5
    return metrics


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=GROUPS)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--images', type=int, default=192, help='0 uses all validation images')
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--disable-cudnn', action='store_true')
    parser.add_argument('--output', type=Path, help='New JSON file for raw counts and percentages')
    args = parser.parse_args()
    if args.images < 0:
        parser.error('--images must be nonnegative')
    if args.output and args.output.exists():
        parser.error(f'{args.output} already exists')
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
    register_all_modules()
    cfg = Config.fromfile(str(CONFIGS / f'{args.group}.py'))
    cfg.model.update(use_pseudo_rpn=False, protect_background=False, use_world_labels=False,
                     balance_world=False, world_file=None, region_clip=None)
    cfg.model.roi_head.ovd_cfg.baron_kd.use_pseudo_boxes = False
    dataset = DATASETS.build(cfg.val_dataloader.dataset)
    pipeline = [item.type for item in cfg.val_dataloader.dataset.pipeline]
    if pipeline.index('Resize') > pipeline.index('LoadAnnotations'):
        raise ValueError('Expected the v2 validation pipeline with original-coordinate GT')
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(args.checkpoint), map_location='cpu', strict=True)
    model = revert_sync_batchnorm(model).to(args.device).eval()
    indices = list(range(len(dataset)))
    random.Random(args.seed).shuffle(indices)
    if args.images:
        indices = indices[:args.images]
    groups = dict(Base=cfg.base_ids, Novel=cfg.novel_ids)
    counts = {key: Counter() for key in groups}
    image_ids = []
    for index in indices:
        batch = model.data_preprocessor(pseudo_collate([dataset[index]]), training=False)
        sample = batch['data_samples'][0]
        image_ids.append(sample.img_id)
        if not len(sample.gt_instances):
            continue
        labels = sample.gt_instances.labels
        gt = sample.gt_instances.bboxes
        # Validation loads original-coordinate annotations *after* resizing the pixels.
        gt = gt * gt.new_tensor([*sample.scale_factor] * 2)
        features = model.extract_feat(batch['inputs'])
        proposals = model.rpn_head.predict(features, [sample], rescale=False)[0].bboxes
        raw = model.roi_head._bbox_forward(features, bbox2roi([gt]))
        scores = raw['cls_score'].float().softmax(dim=-1)
        if not torch.isfinite(scores).all():
            raise ValueError(f'Non-finite prediction for image {sample.img_id}')
        values = box_metrics(gt, labels, proposals, scores)
        for name, category_ids in groups.items():
            # Archive categories in val_full are outside both metrics.
            mask = torch.isin(labels + 1, labels.new_tensor(category_ids))
            counts[name]['gt'] += int(mask.sum())
            counts[name].update({k: int((v & mask).sum()) for k, v in values.items()})

    result = dict(group=args.group, checkpoint=str(args.checkpoint), seed=args.seed,
                  images=len(indices), counts=counts, percentages={})
    for name, group in counts.items():
        result['percentages'][name] = {
            key: round(100 * value / group['gt'], 2) if group['gt'] else None
            for key, value in group.items() if key != 'gt'}
    print(json.dumps(result, indent=2))
    if args.output:
        result['image_ids'] = image_ids
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2)


if __name__ == '__main__':
    main()
