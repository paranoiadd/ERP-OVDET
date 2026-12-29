"""Select unlabeled objects and keep uncertain regions out of the background pool."""

import torch
from mmcv.ops import nms
from mmdet.models.task_modules.samplers import RandomSampler
from mmdet.registry import TASK_UTILS
from mmdet.structures.bbox import bbox_overlaps
from mmengine.structures import InstanceData


def reliable_mask(scores, support, single_min, multi_min):
    return (scores >= single_min) | ((support >= 2) & (scores >= multi_min))


def balanced_teacher_weights(attributes, category_ids, single_min, multi_min,
                             require_consensus=False):
    """Estimate class frequency from the training teacher before random resizing."""
    rows = torch.cat(list(attributes.values()))
    scores, support, labels = rows[:, :3].unbind(1)
    keep = reliable_mask(scores, support, single_min, multi_min)
    if require_consensus:
        keep &= rows[:, 3].bool()
    counts = torch.bincount(labels[keep].long(), minlength=max(category_ids))
    counts = counts[torch.tensor(category_ids) - 1].float()
    active = counts > 0
    factors = torch.ones_like(counts)
    if active.any():
        freq = counts[active]
        # Bound the advantage of a rare, possibly noisy class. Normalize so
        # rebalancing does not also rescale the aggregate teacher classification loss.
        raw = (freq.mean() / freq).sqrt().clamp(0.5, 2.0)
        factors[active] = raw * freq.sum() / (raw * freq).sum()
    return dict(zip(category_ids, factors.tolist()))


def select_regions(candidates, gt_boxes, img_shape, *, single_min, multi_min,
                   ignore_min, limit=16, small_slots=5, min_side=6, base_iou=0.5,
                   nms_iou=0.55, require_consensus=False):
    """Use a stricter threshold for positive supervision than for negative masking."""
    if not 0 <= ignore_min <= multi_min <= single_min <= 1:
        raise ValueError('Expected 0 <= ignore_min <= multi_min <= single_min <= 1')
    if not 0 <= small_slots <= limit or limit < 1:
        raise ValueError('The small-region quota must fit the positive budget')
    boxes = candidates.bboxes
    sides = boxes[:, 2:] - boxes[:, :2]
    h, w = img_shape[:2]
    valid = (sides.amin(1) >= min_side) & (sides.prod(1) < 0.6 * h * w)
    if len(gt_boxes):
        valid &= bbox_overlaps(boxes, gt_boxes).amax(1) < base_iou
    guard = boxes[valid & (candidates.scores >= ignore_min)]
    reliable = reliable_mask(candidates.scores, candidates.support, single_min, multi_min)
    if require_consensus:
        # Overlapping left/right windows can repeat the same false alarm. Keep
        # uncertain regions in the guard even if they lose positive supervision.
        reliable &= candidates.erp_crop
    chosen = candidates[valid & reliable]
    if not len(chosen):
        return chosen, guard

    priority = chosen.scores + 0.1 * (chosen.support >= 2).float()
    _, keep = nms(chosen.bboxes.float(), priority, nms_iou)
    if len(keep) > limit and small_slots:
        sizes = chosen.bboxes[keep, 2:] - chosen.bboxes[keep, :2]
        small = sizes.amin(1) < 32
        reserved = small & (small.long().cumsum(0) <= small_slots)
        keep = torch.cat([keep[reserved], keep[~reserved]])
    return chosen[keep[:limit]], guard


def detection_sample(sample, regions=None, *, labeled=False, guard=None):
    """Create a branch-local target without changing the annotated training sample."""
    result = sample.new()
    gt = sample.gt_instances
    if regions is None or not len(regions):
        result.gt_instances = gt.new()
    else:
        labels = regions.labels if labeled else gt.labels.new_zeros(len(regions))
        result.gt_instances = InstanceData(
            bboxes=torch.cat([gt.bboxes, regions.bboxes]),
            labels=torch.cat([gt.labels, labels]))
        if labeled:
            # Only the teacher positives are discounted. Manual targets retain unit weight.
            quality = regions.scores.sqrt()
            result.gt_instances.quality = torch.cat([quality.new_ones(len(gt)), quality])
            result.gt_instances.set_metainfo(dict(human_count=len(gt)))
    if guard is not None:
        result.gt_instances.set_metainfo(dict(protected_boxes=guard))
    return result


@TASK_UTILS.register_module()
class ErpRegionSampler(RandomSampler):
    def __init__(self, protect_iou=0.5, teacher_reg_side=0, **kwargs):
        super().__init__(**kwargs)
        if teacher_reg_side < 0:
            raise ValueError('teacher_reg_side cannot be negative')
        self.protect_iou = protect_iou
        self.teacher_reg_side = teacher_reg_side

    def sample(self, assign_result, pred_instances, gt_instances, **kwargs):
        guard = gt_instances.get('protected_boxes')
        protected = assign_result.gt_inds.new_zeros(())
        if guard is not None and len(guard):
            overlaps = bbox_overlaps(pred_instances.priors, guard)
            # Never replace a human or teacher positive, even inside a larger object.
            mask = (assign_result.gt_inds == 0) & (overlaps.amax(1) >= self.protect_iou)
            assign_result.gt_inds[mask] = -1
            assign_result.labels[mask] = -1
            protected = mask.sum()

        result = super().sample(assign_result, pred_instances, gt_instances, **kwargs)
        result.protected_count = protected
        result.teacher_count = protected.new_zeros(())
        result.softloc_count = protected.new_zeros(())
        quality = gt_instances.get('quality')
        if quality is not None:
            result.pos_quality = quality[result.pos_assigned_gt_inds]
            result.pos_reg_quality = result.pos_quality.square()
            teacher = result.pos_assigned_gt_inds >= gt_instances.human_count
            result.teacher_count = teacher.sum()
            if self.teacher_reg_side:
                # A pixel of boundary error is a larger fraction of a small
                # teacher box. Do not attenuate human targets or category loss.
                boxes = result.pos_gt_bboxes
                short = (boxes[:, 2:] - boxes[:, :2]).amin(1)
                factor = (short / self.teacher_reg_side).clamp(0, 1).square()
                result.pos_reg_quality *= factor.masked_fill(~teacher, 1)
                result.softloc_count = (teacher & (short < self.teacher_reg_side)).sum()
        return result
