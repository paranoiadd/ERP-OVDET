"""Per-branch RoI supervision for small teacher boxes. Inference is unchanged."""
import torch
from mmdet.registry import MODELS, TASK_UTILS

from ovdet.methods.baron.erp_regions import ErpRegionSampler, detection_sample, select_regions
from ovdet.models.detectors.two_stage import OVDTwoStageDetector

try:
    from .crop import ErpTinyDetector, project_teacher
    from .pseudo_weight import MODES, frozen, weights
except ImportError:
    from crop import ErpTinyDetector, project_teacher
    from pseudo_weight import MODES, frozen, weights


BRANCHES = ('cls', 'reg', 'both')


def configure(cfg, option):
    source, mode, branch = option
    if (mode not in MODES or branch not in BRANCHES or cfg.model.type != 'ErpTinyDetector'
            or cfg.model.train_cfg.rcnn.sampler.type != 'ErpRegionSampler'):
        raise ValueError('unexpected calibration target')
    cfg.model.type = 'ErpReweightedDetector'
    cfg.model.teacher_source = source
    cfg.model.weight_mode = mode
    cfg.model.train_cfg.rcnn.sampler.type = 'ErpReweightedSampler'
    cfg.model.train_cfg.rcnn.sampler.branch = branch


def update_targets(result, targets, branch):
    """Change only the selected teacher loss weights, after proposal assignment and sampling."""
    if branch not in BRANCHES:
        raise ValueError('invalid loss branch')
    idx = result.pos_assigned_gt_inds
    teacher = idx >= targets.human_count
    new = targets.revised_score[idx]
    cls = result.pos_quality
    reg = result.pos_reg_quality
    if new.shape != cls.shape or reg.shape != cls.shape:
        raise ValueError('invalid sampled weights')
    q = new.sqrt()
    if branch in ('cls', 'both'):
        result.pos_quality = torch.where(teacher, q, cls)
    if branch in ('reg', 'both'):
        result.pos_reg_quality = torch.where(teacher, q.square(), reg)
    changed_cls = (result.pos_quality-cls).abs() > 1e-6
    changed_reg = (result.pos_reg_quality-reg).abs() > 1e-6
    return torch.stack((teacher.sum(), changed_cls.sum(), changed_reg.sum(),
                        ((changed_cls | changed_reg) & ~teacher).sum())).detach()


@TASK_UTILS.register_module()
class ErpReweightedSampler(ErpRegionSampler):
    def __init__(self, branch, **kwargs):
        super().__init__(**kwargs)
        if branch not in BRANCHES or self.teacher_reg_side:
            raise ValueError('unexpected weight mode')
        self.branch = branch
        self.totals = None

    def sample(self, assign_result, pred_instances, gt_instances, **kwargs):
        result = super().sample(assign_result, pred_instances, gt_instances, **kwargs)
        if gt_instances.get('revised_score') is not None:
            counts = update_targets(result, gt_instances, self.branch)
            self.totals = counts if self.totals is None else self.totals+counts
        return result


@MODELS.register_module()
class ErpReweightedDetector(ErpTinyDetector):
    def __init__(self, teacher_source, weight_mode, **kwargs):
        super().__init__(**kwargs)
        if not (self.use_world_labels and self.use_pseudo_rpn and self.protect_background
                and self.bank is not None and self.region_clip is None
                and isinstance(self.roi_head.bbox_sampler, ErpReweightedSampler)):
            raise ValueError('requires labeled ERP training with positive and guard regions')
        path, self.weight_sha = frozen(teacher_source)
        rows, self.weight_summary = weights(kwargs['world_file'], path, weight_mode,
                                           kwargs['novel_ids'], self.weight_sha)
        self.revised = {}
        if set(rows) != set(self.bank.images):
            raise ValueError('different teacher image IDs')
        for image, pairs in rows.items():
            scores = torch.from_numpy(pairs)
            if not torch.equal(scores[:, 0], self.bank.attributes[image][:, 0]):
                raise ValueError('different teacher ordering')
            self.revised[image] = scores[:, 1].contiguous()

    def _regions(self, sample):
        human = sample.gt_instances.bboxes
        meta = sample.metainfo
        revised = self.revised[meta['img_id']]
        if meta.get('erp_window'):
            pred = project_teacher(self.bank, meta, human.device, human.dtype, revised=revised)
        else:
            pred = self.bank.regions_for_sample(meta, human)
            pred.revised_score = revised.to(device=human.device)
        # The original score still controls every selection threshold, NMS and guard.
        return select_regions(pred[self.allowed_labels[pred.labels]], human, sample.img_shape,
                              **self.selection)

    def det_loss(self, x, batch_data_samples):
        rpn, roi = [], []
        count = zoom = wrap = 0
        for sample in batch_data_samples:
            chosen, guard = self._regions(sample)
            count += len(chosen)
            rpn.append(detection_sample(sample, chosen))
            local = detection_sample(sample, chosen, labeled=True, guard=guard)
            if len(chosen):
                gt = local.gt_instances
                gt.revised_score = torch.cat([chosen.revised_score.new_ones(gt.human_count),
                                              chosen.revised_score])
            roi.append(local)
            win = sample.get('erp_window', ())
            if win:
                zoom += 1
                wrap += int(win[0] < 0 or win[0]+win[2] > sample.ori_shape[1])
        losses = OVDTwoStageDetector.det_loss(self, x, roi, rpn_data_samples=rpn)
        for key, value in [('pseudo_rpn_boxes', count), ('world_positive_boxes', count),
                           ('zoom_samples', zoom), ('zoom_wrap', wrap)]:
            losses[key] = x[0].new_tensor(float(value), dtype=torch.float32)
        return losses


def verify(model):
    sampler = model.roi_head.bbox_sampler
    if sampler.totals is None:
        raise RuntimeError('sampler received no revised targets')
    seen, cls, reg, human = map(int, sampler.totals.cpu().tolist())
    if (human or not 0 < max(cls, reg) <= seen or ((cls > 0) != (sampler.branch in ('cls','both')))
            or ((reg > 0) != (sampler.branch in ('reg','both')))):
        raise RuntimeError('inactive weight mode or modified a human target')
    return dict(model.weight_summary, branch=sampler.branch, rois=seen, cls_rois=cls,
                reg_rois=reg, changed_human=human, calibration_sha256=model.weight_sha)
