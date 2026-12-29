"""Independently switchable proposal, background and semantic transfer for ERP v2."""

import torch
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox2roi
from mmengine.structures import InstanceData

from ovdet.methods.baron.erp_clip import ErpClipFusion, region_distillation
from ovdet.methods.baron.erp_pseudo_kd import ErpPseudoBoxBank
from ovdet.methods.baron.erp_regions import (
    balanced_teacher_weights, detection_sample, select_regions)
from ovdet.methods.baron.erp_world import ErpWorldFusion
from .two_stage import OVDTwoStageDetector


@MODELS.register_module()
class ErpTransferDetector(OVDTwoStageDetector):
    def __init__(self, classes, novel_ids, selection, use_pseudo_rpn=False,
                 protect_background=False, use_world_labels=False, world_file=None,
                 balance_world=False, region_clip=None, clip_fusion=None,
                 world_fusion=None, **kwargs):
        super().__init__(**kwargs)
        head = self.roi_head.bbox_head
        kd = self.roi_head.baron_kd
        if len(classes) != head.num_classes or not head.reg_class_agnostic:
            raise ValueError('ERP transfer requires the v2 class order and class-agnostic boxes')
        self.use_pseudo_rpn = use_pseudo_rpn
        self.protect_background = protect_background
        self.use_world_labels = use_world_labels
        self.selection = selection
        if (selection.get('require_consensus') and not world_file and
                (use_pseudo_rpn or protect_background or region_clip or use_world_labels)):
            raise ValueError('ERP/crop consensus requires a multiview teacher file')
        self.region_clip = region_clip
        self.fusion = None
        if clip_fusion is not None and world_fusion is not None:
            raise ValueError('Choose one inference expert at a time')
        if clip_fusion is not None:
            self.fusion = ErpClipFusion(classes, novel_ids, **clip_fusion)
        if world_fusion is not None:
            self.fusion = ErpWorldFusion(classes, novel_ids, **world_fusion)

        weights = list(head.loss_cls.class_weight)
        if (not novel_ids or len(set(novel_ids)) != len(novel_ids) or
                any(i < 1 or i > head.num_classes or weights[i - 1] != 0 for i in novel_ids)):
            raise ValueError('Novel IDs must be 1-based held-out categories')
        if balance_world and not use_world_labels:
            raise ValueError('Class balancing requires teacher labels')
        self.bank = kd.pseudo_boxes
        self.register_buffer('allowed_labels', None, persistent=False)
        if world_file:
            config = kwargs['roi_head']['ovd_cfg']['baron_kd']
            self.bank = ErpPseudoBoxBank(world_file, config['boxes_cache']['json_path'],
                                         score_thr=0.0, labeled=True)
            if self.bank.classes != tuple(classes):
                raise ValueError('Teacher and detector classes must use the same order')
            self.allowed_labels = torch.tensor([i + 1 in novel_ids for i in range(len(classes))])
        if (use_pseudo_rpn or protect_background or region_clip) and self.bank is None:
            raise ValueError('Region supervision requires a training proposal bank')
        if use_world_labels:
            if not world_file:
                raise ValueError('use_world_labels requires a labeled world_file')
            # The stock OVD loss sets held-out logits to -inf. Restore only
            # the explicitly queried classes when training on teacher labels.
            factors = {}
            if balance_world:
                factors = balanced_teacher_weights(
                    self.bank.attributes, novel_ids, selection['single_min'], selection['multi_min'],
                    require_consensus=selection.get('require_consensus', False))
            for category_id in novel_ids:
                weights[category_id - 1] = factors.get(category_id, 1.0)
            head.loss_cls.class_weight = weights

    def _regions(self, sample):
        gt = sample.gt_instances
        predictions = self.bank.regions_for_sample(sample.metainfo, gt.bboxes)
        if self.allowed_labels is not None:
            predictions = predictions[self.allowed_labels[predictions.labels]]
        return select_regions(predictions, gt.bboxes, sample.img_shape, **self.selection)

    def det_loss(self, x, batch_data_samples):
        if not (self.use_pseudo_rpn or self.protect_background or self.use_world_labels):
            return super().det_loss(x, batch_data_samples)

        rpn_samples, roi_samples = [], []
        count = 0
        for sample in batch_data_samples:
            selected, guard = self._regions(sample)
            count += len(selected)
            rpn_samples.append(detection_sample(sample, selected)
                               if self.use_pseudo_rpn else sample)
            roi_samples.append(detection_sample(
                sample, selected if self.use_world_labels else None,
                labeled=self.use_world_labels, guard=guard if self.protect_background else None))

        losses = super().det_loss(x, roi_samples, rpn_data_samples=rpn_samples)
        losses['pseudo_rpn_boxes'] = x[0].new_tensor(float(count if self.use_pseudo_rpn else 0))
        losses['world_positive_boxes'] = x[0].new_tensor(float(count if self.use_world_labels else 0))
        return losses

    def run_ovd(self, x, inputs, data_samples, ovd_name):
        losses = super().run_ovd(x, inputs, data_samples, ovd_name)
        if self.region_clip is not None:
            regions = [self._regions(sample)[0] for sample in data_samples]
            options = dict(self.region_clip)
            weight = options.pop('weight')
            losses['loss_region_clip'] = weight * region_distillation(
                self.roi_head, x, inputs, data_samples, regions, **options)
            losses['region_clip_boxes'] = x[0].new_tensor(float(sum(map(len, regions))))
        return losses

    def predict(self, batch_inputs, batch_data_samples, rescale=True):
        if self.fusion is None:
            return super().predict(batch_inputs, batch_data_samples, rescale=rescale)
        features = self.extract_feat(batch_inputs)
        if batch_data_samples[0].get('proposals') is None:
            proposals = self.rpn_head.predict(features, batch_data_samples, rescale=False)
        else:
            proposals = [sample.proposals for sample in batch_data_samples]
        metas = [sample.metainfo for sample in batch_data_samples]
        decoded = self.roi_head.predict_bbox(features, metas, proposals,
                                             rcnn_test_cfg=None, rescale=False)
        results = []
        for image, meta, prediction, proposal in zip(batch_inputs, metas, decoded, proposals):
            if not len(prediction):
                results.append(InstanceData(bboxes=image.new_empty((0, 4)),
                                            scores=image.new_empty(0),
                                            labels=image.new_empty(0, dtype=torch.long)))
                continue
            scores = self.fusion(self.roi_head, image, meta, prediction, proposal)
            # The boxes have already been decoded. Reuse BARON's normal scaling,
            # score threshold, class NMS and common per-image detection budget.
            result = self.roi_head.bbox_head._predict_after_normalize_cls_score(
                bbox2roi([prediction.bboxes]), scores, None, meta,
                rescale=rescale, rcnn_test_cfg=self.test_cfg.rcnn)
            results.append(result)
        return self.add_pred_to_datasample(batch_data_samples, results)
