"""Audit multiview teacher agreement using only the v2 training Base annotations."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from tools.erp_ablation import CONFIGS


def xywh_iou(first, second):
    x, y, w, h = first
    u, v, a, b = second
    width = max(0, min(x + w, u + a) - max(x, u))
    height = max(0, min(y + h, v + b) - max(y, v))
    intersection = width * height
    return intersection / max(1e-8, w * h + a * b - intersection)


def audit(train_file, teacher_file, novel_ids, single_min, multi_min, scale):
    manifest = train_file.read_bytes()
    train = json.loads(manifest)
    teacher = json.loads(teacher_file.read_bytes())
    info = teacher['info']
    if (info.get('teacher') != 'YOLO-World' or info.get('train_sha256') != sha256(manifest).hexdigest()
            or train['images'] != teacher['images'] or train['categories'] != teacher['categories']):
        raise ValueError('Expected a teacher file bound to the same training split')
    images = {image['id']: image for image in train['images']}
    targets = defaultdict(list)
    base = set()
    for row in train['annotations']:
        if not row.get('iscrowd'):
            targets[row['image_id'], row['category_id']].append(row)
            base.add(row['category_id'])
    if not base or base.intersection(novel_ids):
        raise ValueError('Training annotations must contain only Base objects')

    totals = defaultdict(Counter)
    used = set()
    for row in sorted(teacher['annotations'], key=lambda item: -item['score']):
        views = set(row['views'])
        category = row['category_id']
        if category not in base and category not in novel_ids:
            continue
        if row['score'] < (multi_min if len(views) >= 2 else single_min):
            continue
        image_id = row['image_id']
        image = images[image_id]
        h, w = image['height'], image['width']
        ratio = min(max(scale) / max(w, h), min(scale) / min(w, h))
        side = min(row['bbox'][2:]) * ratio
        size = 'lt16' if side < 16 else '16_32' if side < 32 else '32_96' if side < 96 else 'ge96'
        if 'erp' in views and views.intersection({'left', 'right'}):
            view = 'erp_crop'
        elif len(views) == 1:
            view = 'single'
        else:
            view = 'windows_only'

        if category in base:
            # Match once across all views in score order. A second box over a
            # previously matched object cannot count as another recovered object.
            overlaps = [(xywh_iou(row['bbox'], gt['bbox']), gt['id'])
                        for gt in targets[image_id, category]]
            free = [(iou, index) for iou, index in overlaps if iou >= .5 and index not in used]
            if free:
                used.add(max(free)[1])
            best = max((iou for iou, _ in overlaps), default=0.)
            counts = dict(base=1, unique50=int(bool(free)), any50=int(best >= .5),
                          any75=int(best >= .75))
        else:
            counts = dict(novel=1)
        for group in ('all', view, size):
            totals[group].update(counts)

    return {key: dict(values, unique50_percent=round(
        values['unique50'] * 100 / values['base'], 3) if values['base'] else None)
            for key, values in sorted(totals.items())}


def main():
    from mmengine.config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f'{args.output} already exists')
    cfg = Config.fromfile(str(CONFIGS / 'world_partial_small.py'), import_custom_modules=False)
    dataset = cfg.train_dataloader.dataset.datasets[0]
    train = Path(dataset.data_root) / dataset.ann_file
    selection = cfg.model.selection
    # Reuse only the reference resize rule. All matches are on the training split.
    scale = next(t.scale for t in cfg.val_dataloader.dataset.pipeline if t.type == 'Resize')
    result = audit(train, Path(cfg.model.world_file), cfg.novel_ids, selection.single_min,
                   selection.multi_min, scale)
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2)


if __name__ == '__main__':
    main()
