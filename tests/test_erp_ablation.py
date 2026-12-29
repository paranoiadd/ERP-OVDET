import json
import sys
from pathlib import Path

import pytest
from mmengine.config import Config, DictAction

from tools import erp_ablation as run


def test_all_configs_change_only_the_intended_switches():
    expected = {
        # RPN, protect, region geometry, labeled targets, external bank, anchor scale
        'control': (False, False, None, False, False, 8),
        'small': (False, False, None, False, False, 4),
        'rpn': (True, False, None, False, False, 8),
        'protect': (False, True, None, False, False, 8),
        'boxes': (True, True, None, False, False, 8),
        'region_planar': (False, False, False, False, False, 8),
        'region': (False, False, True, False, False, 8),
        'full': (True, True, True, False, False, 8),
        'full_small': (True, True, True, False, False, 4),
        'world_boxes': (True, True, None, False, True, 8),
        'world_labels': (False, False, None, True, True, 8),
        'world_full': (True, True, None, True, True, 8),
        'world_small': (True, True, None, True, True, 4),
        'world_partial': (True, True, None, True, True, 8),
        'world_partial_small': (True, True, None, True, True, 4),
        'world_balanced_small': (True, True, None, True, True, 4),
        'world_consensus_small': (True, True, None, True, True, 4),
        'world_softloc_small': (True, True, None, True, True, 4),
        'world_reliable_small': (True, True, None, True, True, 4),
    }
    assert set(run.GROUPS) == set(expected)
    ref = Config.fromfile(str(run.CONFIGS.parent / 'baron_kd_r50_fpn_erp_v2_modules.py'))
    for group, switches in expected.items():
        cfg = Config.fromfile(str(run.CONFIGS / f'{group}.py'))
        model = cfg.model
        assert (model.use_pseudo_rpn, model.protect_background,
                model.region_clip and model.region_clip.geometry, model.use_world_labels,
                bool(model.world_file), model.rpn_head.anchor_generator.scales[0]) == switches
        assert len(model.novel_ids) == len(set(model.novel_ids)) == 18
        assert not set(model.novel_ids).intersection(cfg.base_ids)
        assert model.clip_fusion is None
        assert model.roi_head.ovd_cfg.baron_kd.use_pseudo_boxes
        assert model.train_cfg.rcnn.sampler.type == 'ErpRegionSampler'
        assert model.roi_head.bbox_head.type == 'ErpRegionBBoxHead'
        loss = model.roi_head.bbox_head.loss_cls
        assert model.balance_world == ('balanced' in group)
        consensus = group in ('world_consensus_small', 'world_reliable_small')
        softloc = group in ('world_softloc_small', 'world_reliable_small')
        assert model.selection.get('require_consensus', False) == consensus
        assert model.train_cfg.rcnn.sampler.get('teacher_reg_side', 0) == (32 if softloc else 0)
        partial = 'partial' in group or 'balanced' in group or softloc or consensus
        assert (loss.type == 'ErpPartialCrossEntropyLoss') == partial
        if partial:
            assert loss.novel_ids == model.novel_ids
        for key in ('val_evaluator', 'test_evaluator', 'val_dataloader', 'train_dataloader',
                    'optim_wrapper', 'param_scheduler', 'randomness', 'load_from', 'train_cfg'):
            assert cfg[key] == ref[key]
        assert model.test_cfg == ref.model.test_cfg


@pytest.fixture()
def training_assets(tmp_path, monkeypatch):
    monkeypatch.setattr(run, 'ROOT', tmp_path)
    monkeypatch.setattr(run, 'FRESH', tmp_path / 'fresh.json')
    monkeypatch.setattr(run, 'WORLD', tmp_path / 'teacher.json')
    for path in [run.FRESH, run.WORLD, tmp_path / 'checkpoints/res50_fpn_soco_star_400.pth',
                 tmp_path / 'checkpoints/clip_vitb32.pth',
                 tmp_path / 'data/metadata/erp_v2_clip_attn12.npy',
                 tmp_path / 'data/four_datasets_merge/releases/v2/annotations/train_base.json']:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    calls = []
    monkeypatch.setattr(run.subprocess, 'run', lambda cmd, **kwargs: calls.append((cmd, kwargs)))
    return calls


def cli(monkeypatch, root, *options):
    monkeypatch.setattr(sys, 'argv', ['erp_ablation.py', *options, '--root', str(root)])
    run.launch(run.parse_args())


def merged(cmd):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    args = parser.parse_args(cmd[cmd.index('--cfg-options'):])
    cfg = Config.fromfile(cmd[2])
    cfg.merge_from_dict(args.cfg_options)
    return cfg


def test_cli_short_run_resume_and_output_isolation(tmp_path, monkeypatch, training_assets):
    root = tmp_path / 'experiments'
    calls = training_assets
    cli(monkeypatch, root, 'smoke', 'world_full', '--gpu', '3', '--steps', '2', '--dry-run')
    assert not root.exists() and not calls
    cli(monkeypatch, root, 'smoke', 'world_full', '--gpu', '3', '--steps', '2')
    cmd, kwargs = calls[-1]
    assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == '3'
    cfg = merged(cmd)
    assert cfg.train_cfg.max_iters == 2 and cfg.val_evaluator is cfg.val_dataloader is None
    assert cfg.default_hooks.checkpoint is cfg.val_cfg is None
    assert (root / '_smoke').is_dir() and not (root / 'world_full').exists()
    cli(monkeypatch, root, 'train', 'world_full', '--until', '10000')
    cfg = merged(calls[-1][0])
    assert cfg.train_cfg.max_iters == 10000 and cfg.param_scheduler[-1].end == 90000
    with pytest.raises(SystemExit, match='Existing run'):
        cli(monkeypatch, root, 'train', 'world_full')
    with pytest.raises(SystemExit, match='last_checkpoint'):
        cli(monkeypatch, root, 'train', 'world_full', '--resume')
    directory = root / 'world_full/seed_3407'
    path = directory / 'iter_10000.pth'
    path.touch()
    (directory / 'last_checkpoint').write_text(str(path), encoding='utf-8')
    with pytest.raises(SystemExit, match='already reached'):
        cli(monkeypatch, root, 'train', 'world_full', '--resume', '--until', '10000')
    cli(monkeypatch, root, 'train', 'world_full', '--resume')
    cmd = calls[-1][0]
    assert cmd[cmd.index('--resume') + 1] == str(path)
    assert merged(cmd).train_cfg.max_iters == 90000
    (directory / 'last_checkpoint').write_text(path.name, encoding='utf-8')
    cli(monkeypatch, root, 'train', 'world_full', '--resume')
    assert str(path) in calls[-1][0]
    (directory / 'last_checkpoint').write_text(str(run.FRESH), encoding='utf-8')
    with pytest.raises(SystemExit, match='another run'):
        cli(monkeypatch, root, 'train', 'world_full', '--resume')


@pytest.mark.parametrize('expert', ['plain', 'clip', 'world'])
def test_eval_preserves_anchor_shape_and_disables_training_inputs(tmp_path, monkeypatch, expert):
    calls = []
    checkpoint = tmp_path / 'iter_10000.pth'
    checkpoint.touch()
    monkeypatch.setattr(run, 'WORLD_EVAL', tmp_path / 'inference.json')
    run.WORLD_EVAL.touch()
    monkeypatch.setattr(run.subprocess, 'run', lambda cmd, **kwargs: calls.append(cmd))
    cli(monkeypatch, tmp_path, 'eval', 'world_balanced_small', '--checkpoint', str(checkpoint),
        *([] if expert == 'plain' else [f'--{expert}']))
    model = merged(calls[-1]).model
    assert not model.roi_head.ovd_cfg.baron_kd.use_pseudo_boxes
    assert model.world_file is model.region_clip is None
    assert not model.balance_world
    assert not any([model.use_pseudo_rpn, model.protect_background, model.use_world_labels])
    assert model.rpn_head.anchor_generator.scales == [4]
    assert bool(model.clip_fusion) == (expert == 'clip')
    assert bool(model.get('world_fusion')) == (expert == 'world')


def test_compare_uses_last_complete_row_and_exact_step(tmp_path):
    def row(step, value):
        return dict(step=step, **{'Base/bbox_mAP_50': .3, 'Novel/bbox_mAP_50': value})
    for stamp, rows in [('a', [row(10000, .04)]),
                        ('b', [row(10000, .07), row(20000, .09), row(10000, None)])]:
        directory = tmp_path / stamp / 'vis_data'
        directory.mkdir(parents=True)
        log = directory / 'scalars.json'
        log.write_text(''.join(json.dumps(r) + '\n' for r in rows) + '{"Novel/bbox_mAP_50":',
                       encoding='utf-8')
    assert run.read_metrics(tmp_path, 10000) == row(10000, .07)
    assert run.read_metrics(tmp_path, 90000) is None


@pytest.mark.parametrize('has_novel', [True, False])
def test_eval_per_class_uses_only_annotated_ids(tmp_path, monkeypatch, has_novel):
    monkeypatch.setattr(run, 'ROOT', tmp_path)
    ann = tmp_path / 'data/four_datasets_merge/releases/v2/annotations/val_novel.json'
    ann.parent.mkdir(parents=True)
    data = dict(images=[dict(id=17, width=60, height=60)],
                categories=[dict(id=i, name=f'label_{i}') for i in (1, 5, 10)],
                annotations=[dict(id=i, image_id=17, category_id=i, area=100,
                                  bbox=[i, i, 10, 10], iscrowd=0) for i in (5, 10)])
    ann.write_text(json.dumps(data), encoding='utf-8')
    checkpoint = tmp_path / 'test.pth'
    checkpoint.touch()

    def predict(cmd, **kwargs):
        cfg = merged(cmd)
        assert cfg.test_evaluator[1].prefix == 'Novel'
        assert 'outfile_prefix' not in cfg.test_evaluator[0]
        file = Path(cfg.test_evaluator[1].outfile_prefix + '.bbox.json')
        rows = [dict(image_id=17, category_id=1, bbox=[5, 5, 10, 10], score=.99)]
        if has_novel:
            rows.append(dict(image_id=17, category_id=5, bbox=[5, 5, 10, 10], score=.9))
        file.write_text(json.dumps(rows), encoding='utf-8')

    monkeypatch.setattr(run.subprocess, 'run', predict)
    cli(monkeypatch, tmp_path, 'eval', 'control', '--checkpoint', str(checkpoint), '--per-class')
    output, = (tmp_path / '_eval').rglob('novel_ap50.json')
    summary = json.loads(output.read_bytes())
    assert summary['mean_ap50_percent'] == (50 if has_novel else 0)
    assert summary['per_class'] == {
        'label_5': dict(gt=1, ap50_percent=100 if has_novel else 0),
        'label_10': dict(gt=1, ap50_percent=0)}
