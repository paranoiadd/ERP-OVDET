"""Prioritize one teacher-confirmed small region in BARON without increasing bag count."""
import torch
from mmdet.registry import MODELS
from mmengine.structures import InstanceData

from ovdet.methods.builder import OVD
from ovdet.methods.baron.erp_pseudo_kd import ErpBaronKD
from ovdet.methods.baron.erp_regions import select_regions
from crop import ErpTinyDetector

MODES = ('tight', 'context', 'shift')


def configure(cfg, mode, steps):
    kd = cfg.model.roi_head.ovd_cfg.baron_kd
    if (cfg.model.type != 'ErpTinyDetector' or kd.type != 'ErpBaronKD' or mode not in MODES
            or not cfg.model.use_world_labels or not kd.use_pseudo_boxes or not kd.use_gt
            or steps >= kd.boxes_cache.start_iter or cfg.model.batch2ovd != dict(kd_batch='baron_kd')):
        raise ValueError('small bag replacement requires an uncached ERP teacher fine-tune')
    kd.type = 'ErpSmallBagKD'
    kd.anchor_mode = mode
    cfg.model.type = 'ErpSmallBagDetector'


def pick(regions, shape, mode):
    """The two controls use exactly the same eligibility and image as the tight view."""
    if mode not in MODES:
        raise KeyError(mode)
    h, w = shape[:2]
    side = regions.bboxes[:, 2:] - regions.bboxes[:, :2]
    short = side.amin(1)
    good = (short >= 8) & (short < 32) & (side.amax(1) < 4*short) & (side[:, 0] <= w/5)
    indices = torch.nonzero(good, as_tuple=False).flatten()
    if not len(indices):
        return regions.bboxes[:0]
    priority = regions.scores[indices] + .1*(regions.support[indices] >= 2).float()
    index = indices[priority.argmax().reshape(1)]
    box = regions.bboxes[index].float()
    if mode == 'tight':
        return box
    size = side[index].float()
    if mode == 'context':
        half = .5*size
        return torch.cat(((box[:, :2]-half).clamp_min(0),
                          torch.minimum(box[:, 2:]+half, box.new_tensor([w, h]))), dim=1)
    # A negative control at the same latitude, with the exact original dimensions.
    # Moving two widths toward the roomier side stays in frame because width <= W/5.
    right = (box[:, 0]+box[:, 2]) <= w
    dx = torch.where(right, 2.*size[:, 0], -2.*size[:, 0])
    box[:, 0] += dx
    box[:, 2] += dx
    return box


def replace_one(selected, anchor):
    if len(selected) < 2 or len(anchor)==0:
        return selected, False
    if len(anchor) != 1:
        raise ValueError('one anchor per image')
    # Keep the highest-ranked global seed even when all its peers are tied.
    keep = selected.scores.argmax()
    candidates = selected.scores.clone()
    candidates[keep] = float('inf')
    index = candidates.argmin().reshape(1)
    boxes = selected.bboxes.clone()
    boxes[index] = anchor.to(boxes)
    return InstanceData(bboxes=boxes, scores=selected.scores, metainfo=selected.metainfo), True


@OVD.register_module()
class ErpSmallBagKD(ErpBaronKD):
    def __init__(self, anchor_mode, **kwargs):
        super().__init__(**kwargs)
        if anchor_mode not in MODES:
            raise ValueError('unexpected small bag policy')
        self.anchor_mode = anchor_mode
        self.counts = dict(images=0, eligible=0, replaced=0, seeds=0, seeds_after=0)

    @torch.no_grad()
    def sample(self, rpn_results, batch_data_sample, **kwargs):
        if self.boxes_cache is not None and self.counts['images']+1 >= self.boxes_cache.start_iter:
            raise RuntimeError('small bags cannot enter the historical proposal cache')
        meta = batch_data_sample.metainfo
        if meta.get('erp_window'):
            raise ValueError('KD requires a full panorama')
        gt = batch_data_sample.gt_instances.bboxes
        pred = self.anchor_bank.regions_for_sample(meta, gt)
        allowed = self.anchor_categories[pred.labels]
        chosen, _ = select_regions(pred[allowed], gt, meta['img_shape'], **self.anchor_selection)
        box = pick(chosen, meta['img_shape'], self.anchor_mode)
        self.counts['images'] += 1
        self.counts['eligible'] += len(box)
        rpn_results.set_metainfo(dict(teacher_anchor=box))
        return super().sample(rpn_results, batch_data_sample, **kwargs)

    def preprocess_proposals(self, proposals, *args, **kwargs):
        original = super().preprocess_proposals(proposals, *args, **kwargs)
        result, changed = replace_one(original, proposals.teacher_anchor)
        self.counts['seeds'] += len(original)
        self.counts['seeds_after'] += len(result)
        self.counts['replaced'] += int(changed)
        return result


@MODELS.register_module()
class ErpSmallBagDetector(ErpTinyDetector):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        kd = self.roi_head.baron_kd
        if (not isinstance(kd, ErpSmallBagKD) or not self.use_world_labels or self.bank is None
                or self.allowed_labels is None):
            raise ValueError('missing training supervision for small bags')
        # Reuse the same in-memory training bank. The detection head and its labels stay unchanged.
        kd.anchor_bank = self.bank
        kd.anchor_selection = self.selection
        kd.register_buffer('anchor_categories', self.allowed_labels.clone(), persistent=False)


def verify(model):
    kd = model.roi_head.baron_kd
    counts = dict(kd.counts)
    if (counts['seeds'] != counts['seeds_after'] or
            not 0 < counts['replaced'] <= counts['eligible'] <= counts['images']):
        raise RuntimeError('small KD replacement inactive or invalid')
    return dict(mode=kd.anchor_mode, **counts)
