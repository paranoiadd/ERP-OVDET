import json

import pytest
import torch
from mmdet.structures import DetDataSample
from mmengine.structures import InstanceData

from ovdet.methods.baron.baron_kd import BaronKD
from ovdet.methods.baron.erp_pseudo_kd import ErpBaronKD, ErpPseudoBoxBank


IMAGES = [dict(id=i, file_name=f'im_{i}.jpg', width=1000, height=500) for i in (7, 8)]
BOXES = [dict(image_id=7, bbox=[100, 20, 200, 60], score=0.7),
         dict(image_id=7, bbox=[500, 300, 100, 60], score=0.4)]
META = dict(img_id=7, img_path='train/im_7.jpg', ori_shape=(500, 1000),
            img_shape=(250, 500), pad_shape=(256, 512), scale_factor=(0.5, 0.5),
            flip=True, flip_direction='horizontal')


def make_bank(tmp_path, images=IMAGES, annotations=BOXES):
    train, pseudo = tmp_path / 'train.json', tmp_path / 'pseudo.json'
    train.write_text(json.dumps(dict(images=IMAGES)), encoding='utf-8')
    pseudo.write_text(json.dumps(dict(images=images, annotations=annotations)), encoding='utf-8')
    return ErpPseudoBoxBank(pseudo, train, score_thr=0.7)


@pytest.mark.parametrize('direction, expected', [
    (None, [50, 10, 150, 40]), ('horizontal', [350, 10, 450, 40]),
    ('vertical', [50, 210, 150, 240]), ('diagonal', [350, 210, 450, 240]),
])
def test_candidate_follows_image_resize_and_flip(tmp_path, direction, expected):
    bank = make_bank(tmp_path)
    meta = dict(META, flip=direction is not None, flip_direction=direction)
    boxes = bank.for_sample(meta, torch.empty(0))
    torch.testing.assert_close(boxes, torch.tensor([expected], dtype=torch.float32))


def test_empty_frame_and_sample_identity(tmp_path):
    bank = make_bank(tmp_path)
    reference = torch.empty(0)
    assert bank.for_sample(dict(META, img_id=8, img_path='train/im_8.jpg'), reference).shape == (0, 4)
    for wrong in [dict(img_path='train/im_8.jpg'), dict(ori_shape=(250, 500))]:
        with pytest.raises(ValueError, match='does not match'):
            bank.for_sample(dict(META, **wrong), reference)


@pytest.mark.parametrize('images, annotations', [
    (IMAGES[1:], BOXES), (IMAGES + [IMAGES[0]], BOXES),
    (IMAGES, [dict(BOXES[0], image_id=9)]), (IMAGES, [dict(BOXES[0], bbox=[0, 0, 1001, 1])]),
])
def test_reject_incompatible_proposals(tmp_path, images, annotations):
    with pytest.raises(ValueError):
        make_bank(tmp_path, images, annotations)


def test_kd_topk_and_batch_counter(tmp_path, monkeypatch):
    sample = DetDataSample(metainfo=META, gt_instances=InstanceData(
        bboxes=torch.tensor([[0., 0., 100., 40.]])))
    rpn = InstanceData(bboxes=torch.tensor([[80., 80., 120., 110.], [10., 10., 35., 40.]]),
                       scores=torch.tensor([0.9, 0.8]))
    model = ErpBaronKD.__new__(ErpBaronKD)
    torch.nn.Module.__init__(model)
    model.use_gt = True
    model.sampling_cfg = dict(topk=1)
    # Inspect the real sampler's input immediately before geometric filtering and NMS.
    monkeypatch.setattr(model, '_sample_on_topk', lambda candidates: candidates)
    monkeypatch.setattr(BaronKD, 'get_losses', lambda *args, **kwargs: {})
    model.pseudo_boxes = None
    baseline = model.sample(rpn, sample)
    torch.testing.assert_close(baseline.bboxes, torch.cat([sample.gt_instances.bboxes, rpn.bboxes[:1]]))
    assert 'pseudo_candidates' not in model.get_losses(torch.empty(0), [baseline])

    model.pseudo_boxes = make_bank(tmp_path)
    observed = model.sample(rpn, sample)
    expected = torch.tensor([[0., 0., 100., 40.], [350., 10., 450., 40.], [80., 80., 120., 110.]])
    torch.testing.assert_close(observed.bboxes, expected)
    torch.testing.assert_close(observed.scores, torch.tensor([1., 1., 0.9]))
    torch.testing.assert_close(sample.gt_instances.bboxes, expected[:1])
    assert model.get_losses(torch.empty(0), [observed, observed])['pseudo_candidates'].item() == 2
