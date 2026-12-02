"""Exercise both training branches on one v2 image without taking an optimizer step."""

import argparse
import json
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.model import revert_sync_batchnorm
from mmengine.runner import load_checkpoint, set_random_seed
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules

import ovdet  # Registers the same model and dataset components as tools/train.py.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--image-id', type=int, default=4)
    parser.add_argument('--disable-cudnn', action='store_true',
                        help='Use native convolution kernels for the local GPU check')
    args = parser.parse_args()
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
    register_all_modules()
    cfg = Config.fromfile(str(args.config))
    set_random_seed(cfg.randomness.seed)

    # Keep both branches and their losses on a 6 GB GPU. These changes apply
    # only to this check, never to the experiment configuration on disk.
    kd = cfg.model.roi_head.ovd_cfg.baron_kd
    kd.sampling_cfg.update(topk=8, max_groups=1, max_permutations=1)
    cfg.model.train_cfg.rcnn.sampler.num = 32
    branch_samples = []
    for dataset_cfg in cfg.train_dataloader.dataset.datasets:
        for transform in dataset_cfg.pipeline:
            if transform.type == 'RandomChoiceResize':
                transform.scales = [(512, 256)]
        dataset = DATASETS.build(dataset_cfg)
        index = next((i for i in range(len(dataset))
                      if dataset.get_data_info(i)['img_id'] == args.image_id), None)
        if index is None:
            raise ValueError(f'Image {args.image_id} must occur in both v2 training branches')
        branch_samples.append(dataset[index])

    model = MODELS.build(cfg.model)
    model.init_weights()
    load_checkpoint(model, cfg.load_from, map_location='cpu')
    model = revert_sync_batchnorm(model).cuda().train()
    batch = model.data_preprocessor(pseudo_collate(branch_samples), training=True)
    with torch.cuda.amp.autocast():
        results = model(**batch, mode='loss')
    for key in ('loss_bag_kd_batch', 'loss_single_kd_batch'):
        if key not in results:
            raise ValueError(f'Missing BARON loss {key}')
    pseudo_count = results.get('pseudo_candidates_kd_batch')
    if kd.get('use_pseudo_boxes', False):
        bank = model.roi_head.baron_kd.pseudo_boxes
        if pseudo_count is None or pseudo_count.item() != len(bank.boxes[args.image_id]):
            raise ValueError('Pseudo candidate count differs from the selected image')
    elif pseudo_count is not None:
        raise ValueError('Pseudo candidates appeared while the switch was off')
    tangent = results.get('teacher_tangent_groups_kd_batch')
    planar = results.get('teacher_planar_groups_kd_batch')
    if kd.get('teacher_reprojection', False):
        if tangent is None or planar is None or (tangent + planar).item() <= 0:
            raise ValueError('The teacher did not account for its region groups')
    elif tangent is not None or planar is not None:
        raise ValueError('Projection counters appeared while the switch was off')
    total, metrics = model.parse_losses(results)
    if not torch.isfinite(total):
        raise ValueError(f'Non-finite total loss: {metrics}')
    total.backward()
    grad = model.roi_head.bbox_head.fc_cls.weight.grad
    if grad is None or not torch.isfinite(grad).all() or grad.abs().max() == 0:
        raise ValueError('The student pseudo-word head has no finite, nonzero gradient')
    measured = {name: round(float(value.detach()), 6) for name, value in metrics.items()}
    measured['image_id'] = args.image_id
    print('ERP_CHECK ' + json.dumps(measured, sort_keys=True))


if __name__ == '__main__':
    main()
