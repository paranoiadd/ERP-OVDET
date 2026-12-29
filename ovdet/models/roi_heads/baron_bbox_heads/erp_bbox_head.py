"""Weight matched RoIs by the confidence of their training target."""

import torch
from mmdet.registry import MODELS

from .convfc_bbox_head import BaronShared4Conv1FCBBoxHead


@MODELS.register_module()
class ErpRegionBBoxHead(BaronShared4Conv1FCBBoxHead):
    def get_targets(self, sampling_results, rcnn_train_cfg, concat=True):
        targets = super().get_targets(sampling_results, rcnn_train_cfg, concat=False)
        for result, cls_weight, reg_weight in zip(sampling_results, targets[1], targets[3]):
            quality = getattr(result, 'pos_quality', None)
            if quality is not None:
                # MMDetection puts positives before negatives. Box coordinates from
                # a teacher are less precise than its category prediction.
                cls_weight[:len(quality)] *= quality
                reg_weight[:len(quality)] *= result.pos_reg_quality[:, None]
        if concat:
            return tuple(torch.cat(values) for values in targets)
        return targets

    def loss_and_target(self, cls_score, bbox_pred, rois, sampling_results,
                        rcnn_train_cfg, **kwargs):
        result = super().loss_and_target(
            cls_score, bbox_pred, rois, sampling_results, rcnn_train_cfg, **kwargs)
        for name, attr in [('protected_rois', 'protected_count'),
                           ('world_positive_rois', 'teacher_count'),
                           ('softened_teacher_rois', 'softloc_count')]:
            counts = [getattr(sample, attr) for sample in sampling_results]
            result['loss_bbox'][name] = torch.stack(counts).float().sum()
        return result
