import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from mmdet.models.task_modules.assigners import AssignResult
from mmdet.structures import DetDataSample
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData

from ovdet.methods.baron import erp_clip
from ovdet.methods.baron.erp_pseudo_kd import ErpPseudoBoxBank
from ovdet.methods.baron.erp_regions import (
    ErpRegionSampler, balanced_teacher_weights, detection_sample, select_regions)
from ovdet.methods.baron.erp_world import ErpWorldFusion
from ovdet.models.losses.erp_partial_ce import ErpPartialCrossEntropyLoss
from ovdet.models.roi_heads.baron_bbox_heads.erp_bbox_head import ErpRegionBBoxHead
from tools.audit_erp_world import audit
from tools.build_erp_world_teacher import fuse_views
from tools.diagnose_erp_transfer import box_metrics
from tools.eval_erp_world_reference import predictions


def regions(boxes, scores, support, labels):
    return InstanceData(bboxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                        scores=torch.tensor(scores, dtype=torch.float32),
                        support=torch.tensor(support, dtype=torch.long),
                        labels=torch.tensor(labels, dtype=torch.long))


def test_teacher_identity_and_box_alignment(tmp_path):
    train = tmp_path / 'train.json'
    teacher = tmp_path / 'teacher.json'
    images = [dict(id=1, file_name='a.jpg', width=1000, height=500)]
    cats = [dict(id=1, name='person'), dict(id=2, name='car')]
    train.write_text(json.dumps(dict(images=images, categories=cats)), encoding='utf-8')
    digest = hashlib.sha256(train.read_bytes()).hexdigest()
    info = dict(train_sha256=digest, teacher='YOLO-World')
    ann = dict(image_id=1, bbox=[100, 0, 60, 50], score=0.75, category_id=2,
               views=['erp', 'erp', 'left'])
    payload = dict(images=images, categories=cats, info=info, annotations=[ann])
    teacher.write_text(json.dumps(payload), encoding='utf-8')
    bank = ErpPseudoBoxBank(teacher, train, 0.1, labeled=True)
    meta = dict(img_id=1, img_path='train/a.jpg', img_shape=(250, 500),
                ori_shape=(500, 1000), flip=True, flip_direction='horizontal',
                scale_factor=(0.5, 0.5))
    result = bank.regions_for_sample(meta, torch.empty(0))
    assert result.bboxes.tolist() == [[420, 0, 450, 25]]
    assert result.labels.tolist() == [1]
    assert result.scores.tolist() == [0.75]
    assert result.support.tolist() == [2]
    assert result.erp_crop.tolist() == [True]
    for bad in [dict(categories=cats[::-1]), dict(info=dict(info, train_sha256='x')),
                dict(annotations=[dict(ann, category_id=42)])]:
        teacher.write_text(json.dumps(dict(payload, **bad)), encoding='utf-8')
        with pytest.raises(ValueError):
            ErpPseudoBoxBank(teacher, train, 0.1, labeled=True)


def test_training_audit_counts_only_the_first_matching_base_detection(tmp_path):
    train = tmp_path / 'train.json'
    teacher = tmp_path / 'teacher.json'
    data = dict(images=[dict(id=1, width=200, height=100)],
                categories=[dict(id=1, name='person'), dict(id=2, name='car')])
    gt = dict(id=101, image_id=1, category_id=1, bbox=[0, 0, 20, 20])
    train.write_text(json.dumps(dict(data, annotations=[gt])), encoding='utf-8')
    info = dict(teacher='YOLO-World', train_sha256=hashlib.sha256(train.read_bytes()).hexdigest())
    rows = [dict(gt, score=.4, views=['left']), dict(gt, score=.8, views=['erp', 'left']),
            dict(gt, score=.3, views=['right']),
            dict(gt, category_id=2, score=.2, views=['left', 'right'])]
    teacher.write_text(json.dumps(dict(data, info=info, annotations=rows)), encoding='utf-8')
    stats = audit(train, teacher, [2], .35, .18, (200, 100))
    assert stats['all'] == dict(base=2, any50=2, any75=2, unique50=1,
                                unique50_percent=50., novel=1)
    assert stats['16_32'] == stats['all']
    assert stats['erp_crop']['unique50'] == 1 and stats['single']['unique50'] == 0
    assert stats['windows_only']['unique50_percent'] is None
    with pytest.raises(ValueError, match='only Base'):
        audit(train, teacher, [1], .35, .18, (200, 100))


def test_erp_and_crop_consensus_protects_ambiguous_windows(tmp_path):
    train = tmp_path / 'train.json'
    teacher = tmp_path / 'teacher.json'
    data = dict(images=[dict(id=1, file_name='a.jpg', width=200, height=100)],
                categories=[dict(id=1, name='car')])
    train.write_text(json.dumps(data), encoding='utf-8')
    data['info'] = dict(teacher='YOLO-World',
                        train_sha256=hashlib.sha256(train.read_bytes()).hexdigest())
    views = [['erp'], ['left', 'right'], ['erp', 'right'], ['erp', 'erp'], ['left', 'erp']]
    data['annotations'] = [
        dict(image_id=1, category_id=1, views=view, score=score, bbox=[x*32, 4, 20, 16])
        for x, (view, score) in enumerate(zip(views, [.9, .6, .25, .8, .16]))]
    teacher.write_text(json.dumps(data), encoding='utf-8')
    bank = ErpPseudoBoxBank(teacher, train, 0, labeled=True)
    meta = dict(img_id=1, img_path='a.jpg', ori_shape=(100, 200),
                scale_factor=(1., 1.), flip=False)
    gt = torch.empty(0, 4)
    candidates = bank.regions_for_sample(meta, gt)
    kwargs = dict(single_min=.35, multi_min=.18, ignore_min=.15)
    original, guard = select_regions(candidates, gt, (100, 200), **kwargs)
    kept, protected = select_regions(candidates, gt, (100, 200), require_consensus=True, **kwargs)
    assert len(original) == 4 and len(guard) == 5
    torch.testing.assert_close(guard, protected)
    assert kept.bboxes.tolist() == [[64, 4, 84, 20]]


def test_merge_votes_once_per_view():
    import numpy as np
    box = np.array([10., 20., 100., 200.])
    a, b = list(fuse_views([(box, .9, 'erp'), (box + 1, .8, 'erp'),
                            (box + 3, .45, 'left'), (box + 300, .2, 'right')]))
    assert a == dict(bbox=[11, 21, 90, 180], score=.9, views=['erp', 'left'])
    assert b['views'] == ['right']


def test_teacher_only_budget_and_coordinates():
    cfg = ConfigDict(score_thr=.01, nms=dict(type='nms', iou_threshold=.5), max_per_img=2)
    rows = [dict(category_id=i, bbox=[10., 30., 60., 70.], score=s)
            for i, s in [(1, .8), (1, .9), (2, .7), (3, .5)]]
    out = predictions(rows, 3, cfg)
    assert out['labels'].tolist() == [0, 1]
    torch.testing.assert_close(out['scores'], torch.tensor([.9, .7]))
    assert out['bboxes'].tolist() == [[10, 30, 70, 100]] * 2
    assert predictions([], 3, cfg)['bboxes'].shape == (0, 4)


def test_gt_box_diagnostics_separate_recall_from_classification():
    gt = torch.tensor([[0., 0., 30., 30.], [60., 60., 90., 90.]])
    labels = torch.tensor([0, 1])
    scores = torch.tensor([[.3, .1, .6], [.8, .1, .1]])
    proposals = torch.cat([gt[:1].repeat(100, 1), gt[1:]])
    result = box_metrics(gt, labels, proposals, scores)
    assert result['rpn_100'].tolist() == [True, False]
    assert result['rpn_300'].all() and result['rpn_1000'].all()
    assert result['foreground_correct'].tolist() == [True, False]
    assert result['background_over_half'].tolist() == [True, False]
    assert not result['including_bg_correct'].any()
    assert not box_metrics(gt, labels, proposals[:0], scores)['rpn_1000'].any()


def test_selection_disjoint_from_human_boxes_and_guard_is_wider():
    candidates = regions([[0, 0, 30, 30], [50, 0, 80, 30], [120, 0, 160, 40],
                          [200, 0, 225, 20], [250, 0, 280, 4], [51, 0, 81, 30]],
                         [.99, .88, .52, .42, .99, .94], [1, 1, 2, 1, 1, 1], list(range(6)))
    gt = candidates.bboxes[:1]
    chosen, guard = select_regions(candidates, gt, (200, 400), single_min=.8, multi_min=.5,
                                   ignore_min=.3)
    assert chosen.labels.tolist() == [5, 2]
    assert len(guard) == 4
    assert len(candidates) == 6
    with pytest.raises(ValueError):
        select_regions(candidates, gt, (200, 400), single_min=.2, multi_min=.5, ignore_min=.1)


def test_small_quota_and_empty_selection():
    candidates = regions([[0, 0, 60, 60], [70, 0, 130, 60], [150, 0, 170, 20]],
                         [.9, .8, .6], [1, 1, 1], [1, 2, 3])
    args = dict(single_min=.5, multi_min=.4, ignore_min=.3, small_slots=1, limit=2)
    chosen, _ = select_regions(candidates, torch.empty(0, 4), (200, 400), **args)
    assert sorted(chosen.labels.tolist()) == [1, 3]
    chosen, guard = select_regions(candidates[:0], torch.empty(0, 4), (200, 400), **args)
    assert len(chosen) == len(guard) == 0


def test_class_balance_uses_the_selected_views():
    data = {1: torch.tensor([[.9, 2, 0, 0]] * 10 + [[.8, 2, 0, 1]] + [[.8, 2, 1, 1]])}
    assert balanced_teacher_weights(data, [1, 2], .35, .18)[1] < 1
    assert balanced_teacher_weights(data, [1, 2], .35, .18, True) == {1: 1., 2: 1.}


def test_balance_counts_only_reliable_novel_predictions():
    attributes = {1: torch.tensor([[.9, 1, 0]] * 9 + [[.2, 1, 1]] * 20),
                  2: torch.tensor([[.2, 2, 1], [.9, 1, 3]])}
    weights = balanced_teacher_weights(attributes, [1, 2, 3], .35, .18)
    assert weights[2] > 1 > weights[1]
    assert weights[3] == 1 and 4 not in weights
    assert 9 * weights[1] + weights[2] == pytest.approx(10)
    empty = balanced_teacher_weights({1: torch.empty(0, 3)}, [2], .35, .18)
    assert empty == {2: 1.0}


@pytest.mark.parametrize('side', [0, 32, 60])
def test_sampler_preserves_human_and_teacher_positives_and_discounts_only_teacher(side):
    sample = DetDataSample(gt_instances=InstanceData(
        bboxes=torch.tensor([[0., 0., 20., 20.]]), labels=torch.tensor([1])))
    pseudo = regions([[30, 0, 60, 30]], [.25], [2], [3])
    boxes = torch.tensor([[0., 0., 20., 20.], [30., 0., 60., 30.],
                          [80., 0., 95., 15.], [110., 0., 130., 20.]])
    roi = detection_sample(sample, pseudo, labeled=True, guard=boxes[:3])
    rpn = detection_sample(sample, pseudo)
    assert sample.gt_instances.labels.tolist() == [1]
    assert sample.gt_instances.get('protected_boxes') is None
    assert rpn.gt_instances.labels.tolist() == [1, 0]
    assert roi.gt_instances.labels.tolist() == [1, 3]
    assign = AssignResult(2, torch.tensor([1, 2, 0, 0]), torch.tensor([1., 1., 0., 0.]),
                          torch.tensor([1, 3, -1, -1]))
    sampler = ErpRegionSampler(num=4, pos_fraction=.5, add_gt_as_proposals=False,
                               teacher_reg_side=side)
    result = sampler.sample(assign, InstanceData(priors=boxes), roi.gt_instances)
    assert result.pos_inds.tolist() == [0, 1]
    assert result.neg_inds.tolist() == [3]
    assert result.protected_count == 1 and result.teacher_count == 1
    head = ErpRegionBBoxHead.__new__(ErpRegionBBoxHead)
    torch.nn.Module.__init__(head)
    head.num_classes = 5
    head.reg_decoded_bbox = True
    targets = head.get_targets([result], ConfigDict(pos_weight=-1))
    assert targets[0].tolist() == [1, 3, 5]
    assert targets[1].tolist() == [1., .5, 1.]
    factor = min(1, 30 / side) ** 2 if side else 1.
    torch.testing.assert_close(targets[3], torch.tensor([[1.] * 4, [.25 * factor] * 4, [0.] * 4]))
    assert result.softloc_count == int(side > 30)


def test_erp_context_wraps_only_full_panoramas():
    meta = dict(ori_shape=(100, 200), img_shape=(100, 200))
    boxes = torch.tensor([[0., 40., 20., 60.], [110., 2., 130., 22.]])
    windows, pad = erp_clip.context_boxes(boxes, meta, context=1.5, geometry=True)
    assert pad == 50 and windows[0].tolist() == [45., 35., 75., 65.]
    assert windows[1, 2] - windows[1, 0] > 30
    for geometry, shape in [(False, (100, 200)), (True, (100, 180))]:
        windows, pad = erp_clip.context_boxes(boxes, dict(meta, ori_shape=shape), 1.5, geometry)
        assert not pad and windows[0].tolist() == [0., 35., 25., 65.]


def test_empty_kd_is_differentiable():
    x = torch.ones((1, 2, 2, 2), requires_grad=True)
    loss = erp_clip.region_distillation(None, [x], None, [], [regions([], [], [], [])],
                                        context=1.4, geometry=True)
    loss.backward()
    assert loss.item() == 0 and x.grad.abs().sum().item() == 0


def test_partial_loss_reduces_novel_negative_gradient_only_on_background_rows():
    logits = torch.tensor([[1., 2., 5., .5]] * 3, requires_grad=True)
    labels = torch.tensor([0, 1, 3])
    weights = [1., 1., 0., .7]

    def grad(factor):
        loss = ErpPartialCrossEntropyLoss(novel_ids=[2], background_factor=factor,
                                           class_weight=weights)
        return torch.autograd.grad(loss(logits, labels), logits)[0]

    plain, partial = grad(1), grad(.1)
    torch.testing.assert_close(plain[:2], partial[:2])
    assert 0 < partial[2, 1] < plain[2, 1]
    assert partial[1, 1] < 0
    assert (partial[:, 2] == 0).all()


def test_clip_rescoring_preserves_base_and_background_and_budget(monkeypatch):
    fusion = erp_clip.ErpClipFusion(['chair', 'sofa'], [2], topk=1)
    fusion.text_features = torch.eye(2)
    boxes = torch.tensor([[0., 0., 15., 15.], [30., 0., 50., 20.]])
    pred = InstanceData(bboxes=boxes, scores=torch.tensor([[.1, .1, .8], [.1, .04, .86]]))
    proposals = InstanceData(bboxes=boxes, scores=torch.tensor([.7, .9]))
    monkeypatch.setattr(erp_clip, 'crop_features', lambda *args: torch.tensor([[0., 1.]]))
    image = torch.zeros(3, 32, 64)
    out = fusion(SimpleNamespace(), image, {}, pred, proposals)
    torch.testing.assert_close(out[:, [0, 2]], pred.scores[:, [0, 2]])
    torch.testing.assert_close(out[0], pred.scores[0])
    assert out[1, 1] > .4 and pred.scores[1, 1] < .05
    fusion.clip_weight = 0
    assert fusion(None, image, {}, pred, proposals) is pred.scores


def test_world_rescores_only_existing_novel_matches(tmp_path):
    names = ['chair', 'sofa']
    info = dict(role='inference_only', teacher='YOLO-World', vocabulary=names)
    data = dict(shape=[100, 200], detections=[
        dict(category_id=2, bbox=[20., 0., 80., 40.], score=.9, views=['left', 'erp']),
        dict(category_id=1, bbox=[110., 0., 50., 40.], score=.99, views=['right']),
        dict(category_id=2, bbox=[0., 60., 30., 30.], score=1., views=['erp']),
    ])
    path = tmp_path / 'expert.json'
    path.write_text(json.dumps(dict(info=info, predictions={'a.jpg': data})), encoding='utf-8')
    fusion = ErpWorldFusion(names, [2], path)
    boxes = torch.tensor([[10., 0., 50., 20.], [55., 0., 80., 20.]])
    pred = InstanceData(bboxes=boxes.clone(), scores=torch.tensor([[.1, .01, .89], [.1, .1, .8]]))
    proposals = InstanceData(bboxes=boxes.clone(), scores=torch.tensor([1., .9]))
    meta = dict(img_path='val/a.jpg', ori_shape=(100, 200), scale_factor=(.5, .5))
    out = fusion(None, None, meta, pred, proposals)
    assert out.shape == pred.scores.shape
    torch.testing.assert_close(out[0], torch.tensor([.1, .9, .89]))
    torch.testing.assert_close(out[1], pred.scores[1])
    torch.testing.assert_close(pred.bboxes, boxes)
    with pytest.raises(ValueError):
        fusion(None, None, dict(meta, flip=True), pred, proposals)
    with pytest.raises(ValueError):
        ErpWorldFusion(names[::-1], [2], path)
    train = tmp_path / 'train.json'
    train.write_text(json.dumps(dict(images=[], categories=[])), encoding='utf-8')
    with pytest.raises(ValueError, match='provenance'):
        ErpPseudoBoxBank(path, train, 0, labeled=True)
