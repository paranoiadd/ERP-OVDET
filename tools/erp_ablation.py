"""Launch one ERP v2 ablation per process and compare matched validation steps."""

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs/baron/ov_erp/transfer'
GROUPS = sorted(p.stem for p in CONFIGS.glob('*.py') if not p.stem.endswith('_eval'))
DEFAULT_ROOT = ROOT / 'work_dirs/erp_transfer'
FRESH = ROOT / 'pseudo_words/outputs/erp_v2_train_fresh.json'
WORLD = ROOT / 'data/metadata/erp_v2_world_train.json'
WORLD_EVAL = ROOT / 'work_dirs/erp_eval_cache/world_v2_predictions.json'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('smoke', 'train', 'eval', 'compare'):
        cmd = commands.add_parser(action)
        cmd.add_argument('--root', type=Path, default=DEFAULT_ROOT)
        cmd.add_argument('--seed', type=int, default=3407)
        if action == 'compare':
            cmd.add_argument('--step', type=int, default=90000)
            continue
        cmd.add_argument('group', choices=GROUPS)
        cmd.add_argument('--gpu', help='One visible device ID or UUID. Defaults to the environment.')
        cmd.add_argument('--dry-run', action='store_true')
        if action == 'smoke':
            cmd.add_argument('--steps', default=4, type=int)
        if action == 'train':
            cmd.add_argument('--resume', action='store_true')
            cmd.add_argument('--until', type=int, default=90000,
                             choices=range(10000, 90001, 10000), metavar='STEP',
                             help='Stop at a validation step. Keep the 90k LR schedule.')
        if action == 'eval':
            cmd.add_argument('--checkpoint', type=Path, required=True)
            cmd.add_argument('--per-class', action='store_true',
                             help='Save COCO detections and AP50 for each annotated Novel class')
            expert = cmd.add_mutually_exclusive_group()
            expert.add_argument('--clip', action='store_true', help='Enable CLIP rescoring')
            expert.add_argument('--world', action='store_true',
                                help='Use the additional YOLO-World inference cache')
    args = parser.parse_args()
    if getattr(args, 'steps', 1) <= 0:
        parser.error('--steps must be positive')
    if args.seed < 0 or args.seed >= 2**32:
        parser.error('Use a seed in [0, 2**32)')
    if getattr(args, 'gpu', None) is not None and (not args.gpu.strip() or ',' in args.gpu):
        parser.error('--gpu expects one device')
    return args


def read_metrics(run, step):
    metrics = None
    for log in sorted(run.glob('*/vis_data/scalars.json')):
        with log.open(encoding='utf-8') as stream:
            for line in stream:
                if 'Novel/bbox_mAP_50' not in line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # A live run may still be writing its last validation row.
                    if not line.endswith('\n'):
                        continue
                    raise
                keys = ('Base/bbox_mAP_50', 'Novel/bbox_mAP_50')
                if row.get('step') == step and all(
                        isinstance(row.get(key), (int, float)) and math.isfinite(row[key])
                        for key in keys):
                    metrics = row
    return metrics


def compare(args):
    rows = {}
    for name in GROUPS:
        run = args.root / name / f'seed_{args.seed}'
        if run.is_dir():
            rows[name] = read_metrics(run, args.step)
    if not rows:
        raise SystemExit(f'No training directories under {args.root} for seed {args.seed}')
    print(f'seed={args.seed}  step={args.step}  AP in %, delta in percentage points')
    print(f'{"group":18} {"Base50":>8} {"Novel50":>8} {"delta":>8} {"NovelAP":>8} {"Novel75":>8}')
    for name, row in rows.items():
        if row is None:
            print(f'{name:18} no matching validation')
            continue
        base = row['Base/bbox_mAP_50'] * 100
        novel = row['Novel/bbox_mAP_50'] * 100
        delta = 'n/a'
        if rows.get('control'):
            delta = f'{novel - rows["control"]["Novel/bbox_mAP_50"] * 100:+.2f}'
        ap = row.get('Novel/bbox_mAP', float('nan')) * 100
        ap75 = row.get('Novel/bbox_mAP_75', float('nan')) * 100
        print(f'{name:18} {base:8.2f} {novel:8.2f} {delta:>8} {ap:8.2f} {ap75:8.2f}')


def novel_breakdown(annotation, detections, output):
    """Measure AP50 on the same final detections, without a second model pass."""
    from collections import Counter
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(annotation))
    # v2 retains all 71 IDs in val_novel.json to preserve the original label map.
    counts = Counter(row['category_id'] for row in gt.anns.values() if not row.get('iscrowd'))
    if not counts:
        raise ValueError('No annotated Novel instances')
    ids = sorted(counts)
    rows = [row for row in json.loads(detections.read_bytes()) if row['category_id'] in counts]
    values = np.zeros(len(ids))
    if rows:
        gt.dataset.setdefault('info', {})
        evaluator = COCOeval(gt, gt.loadRes(rows), 'bbox')
        params = evaluator.params
        params.catIds = ids
        params.iouThrs = np.array([0.5])
        params.maxDets = [100]
        params.areaRng = [params.areaRng[0]]
        params.areaRngLbl = ['all']
        evaluator.evaluate()
        evaluator.accumulate()
        precision = evaluator.eval['precision'][0, :, :, 0, 0]
        if (precision < 0).any():
            raise ValueError('No valid ground truth for an annotated category')
        values = precision.mean(axis=0) * 100

    table = {}
    print('Novel class             GT    AP50 (%)')
    for category_id, value in zip(ids, values):
        name = gt.cats[category_id]['name']
        table[name] = dict(gt=counts[category_id], ap50_percent=round(float(value), 3))
        print(f'{name:20} {counts[category_id]:5} {value:10.3f}')
    summary = dict(mean_ap50_percent=round(float(values.mean()), 3), per_class=table)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(f'Novel AP50 {values.mean():.3f}%  {output}')


def launch(args):
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(ROOT), env.get('PYTHONPATH')]))
    if args.gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = args.gpu
    env.setdefault('OMP_NUM_THREADS', '2')
    env.setdefault('MKL_NUM_THREADS', '2')
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('TOKENIZERS_PARALLELISM', 'false')
    if os.name == 'nt':
        # MMEngine reads compiler output while collecting the Windows environment.
        env.setdefault('PYTHONUTF8', '1')
    root = args.root.resolve()
    experiment = Path(args.group) / f'seed_{args.seed}'
    run = root / experiment
    config = CONFIGS / f'{args.group}.py'
    options = [f'randomness.seed={args.seed}']
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if args.action == 'eval':
        expert = 'world' if args.world else ('clip' if args.clip else 'plain')
        run = root / '_eval' / experiment / expert / stamp
        if not args.checkpoint.is_file():
            raise SystemExit(f'Checkpoint not found: {args.checkpoint}')
        if args.world and not WORLD_EVAL.is_file():
            raise SystemExit(f'Missing inference cache: {WORLD_EVAL}')
        if args.per_class:
            options.append(f'test_evaluator.1.outfile_prefix={(run / "detections").as_posix()}')
        if expert != 'plain':
            config = CONFIGS / f'{expert}_eval.py'
            if args.group == 'small' or args.group.endswith('_small'):
                options.append('model.rpn_head.anchor_generator.scales=[4]')
        else:
            # Evaluation needs only detector weights, labels and the validation images.
            options.extend(['model.use_pseudo_rpn=False', 'model.protect_background=False',
                            'model.use_world_labels=False', 'model.balance_world=False',
                            'model.world_file=None',
                            'model.region_clip=None',
                            'model.roi_head.ovd_cfg.baron_kd.use_pseudo_boxes=False'])
        command = [sys.executable, 'tools/test.py', str(config), str(args.checkpoint.resolve())]
    else:
        required = [FRESH, ROOT / 'checkpoints/res50_fpn_soco_star_400.pth',
                    ROOT / 'checkpoints/clip_vitb32.pth',
                    ROOT / 'data/metadata/erp_v2_clip_attn12.npy',
                    ROOT / 'data/four_datasets_merge/releases/v2/annotations/train_base.json']
        if args.group.startswith('world_'):
            required.append(WORLD)
        for path in required:
            if not path.is_file():
                raise SystemExit(f'Missing training asset: {path}')
        command = [sys.executable, 'tools/train.py', str(config)]
        if args.action == 'smoke':
            run = root / '_smoke' / experiment / stamp
            options.extend([f'train_cfg.max_iters={args.steps}', 'val_cfg=None',
                            'val_dataloader=None', 'val_evaluator=None',
                            'default_hooks.logger.interval=1', 'default_hooks.checkpoint=None'])
        else:
            options.append(f'train_cfg.max_iters={args.until}')
            if args.resume:
                pointer = run / 'last_checkpoint'
                if not pointer.is_file():
                    raise SystemExit(f'No last_checkpoint in {run}')
                checkpoint = Path(pointer.read_text(encoding='utf-8').strip())
                if not checkpoint.is_absolute():
                    checkpoint = (run if checkpoint.parent == Path('.') else ROOT) / checkpoint
                if not checkpoint.is_file():
                    raise SystemExit(f'Cannot resume from {checkpoint}')
                if checkpoint.parent.resolve() != run.resolve():
                    raise SystemExit(f'Checkpoint belongs to another run: {checkpoint}')
                if checkpoint.stem.startswith('iter_') and checkpoint.stem[5:].isdigit():
                    if int(checkpoint.stem[5:]) >= args.until:
                        raise SystemExit(f'{checkpoint.name} already reached --until {args.until}')
                command.extend(['--resume', str(checkpoint)])
            elif run.exists():
                raise SystemExit(f'Existing run: {run}. Use --resume or choose another --root.')

    command.extend(['--work-dir', str(run), '--cfg-options', *options])
    print(f'cwd={ROOT}   CUDA_VISIBLE_DEVICES={env.get("CUDA_VISIBLE_DEVICES", "inherited")}')
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        if not getattr(args, 'resume', False):
            run.mkdir(parents=True, exist_ok=False)
        if os.name == 'posix' and args.action == 'train':
            import fcntl
            # A checkpoint pointer exists while training, too. Prevent a second
            # --resume from concurrently writing this group's logs and weights.
            with (run / '.train.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise SystemExit(f'Another trainer is using {run}')
                subprocess.run(command, cwd=ROOT, env=env, check=True, pass_fds=(lock.fileno(),))
        else:
            subprocess.run(command, cwd=ROOT, env=env, check=True)
        if args.action == 'eval' and args.per_class:
            novel_breakdown(ROOT / 'data/four_datasets_merge/releases/v2/annotations/val_novel.json',
                            run / 'detections.bbox.json', run / 'novel_ap50.json')


if __name__ == '__main__':
    arguments = parse_args()
    if arguments.action == 'compare':
        compare(arguments)
    else:
        launch(arguments)
