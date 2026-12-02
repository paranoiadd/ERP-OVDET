import json
import math
from pathlib import Path

import torch
from mmdet.structures.bbox import bbox_flip, scale_boxes
from mmengine.logging import MMLogger

from ovdet.methods.builder import OVD
from .baron_kd import BaronKD


def _image_index(images):
    index = {}
    names = set()
    for image in images:
        image_id = image['id']
        name = image['file_name']
        if image_id in index or name in names:
            raise ValueError(f'Duplicate image ID or file name: {image_id}, {name}')
        names.add(name)
        index[image_id] = (name, image['height'], image['width'])
    return index


class ErpPseudoBoxBank:
    """Scored COCO xywh boxes in the released training panoramas' pixel frame."""

    def __init__(self, proposal_file, train_ann_file, score_thr):
        if not 0 <= score_thr <= 1:
            raise ValueError('pseudo_score_thr must be between 0 and 1')
        if not proposal_file or not train_ann_file:
            raise ValueError('Pseudo boxes need pseudo_box_file and the training '
                             'annotation path (pseudo_train_ann_file or boxes_cache.json_path)')
        with Path(train_ann_file).open(encoding='utf-8') as stream:
            self.images = _image_index(json.load(stream)['images'])
        with Path(proposal_file).open(encoding='utf-8') as stream:
            proposals = json.load(stream)
        if _image_index(proposals['images']) != self.images:
            raise ValueError('Pseudo image IDs, file names and dimensions must match the '
                             'entire training manifest. List zero-proposal images too.')

        per_image = {image_id: [] for image_id in self.images}
        for ann in proposals['annotations']:
            image_id = ann['image_id']
            if image_id not in self.images:
                raise ValueError(f'Pseudo box references non-training image {image_id}')
            name, height, width = self.images[image_id]
            x, y, w, h = ann['bbox']
            score = ann['score']
            x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
            if not (all(math.isfinite(v) for v in (x, y, w, h, score))
                    and 0 <= score <= 1 and x1 < x2 and y1 < y2
                    and x >= -1e-3 and y >= -1e-3
                    and x + w <= width + 1e-3 and y + h <= height + 1e-3):
                raise ValueError(f'Invalid scored COCO xywh box for {name}: {ann}')
            if score >= score_thr:
                per_image[image_id].append((x1, y1, x2, y2))
        self.boxes = {image_id: torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
                      for image_id, boxes in per_image.items()}
        total = sum(map(len, per_image.values()))
        covered = sum(bool(boxes) for boxes in per_image.values())
        MMLogger.get_current_instance().info(
            f'BARON pseudo candidates: {total} boxes at score >= {score_thr:g}, '
            f'{covered}/{len(self.images)} training panoramas, from {proposal_file}')

    def for_sample(self, meta, reference):
        image_id = meta['img_id']
        name, height, width = self.images[image_id]
        parts = Path(meta['img_path'].replace('\\', '/')).parts
        expected = Path(name).parts
        if parts[-len(expected):] != expected or tuple(meta['ori_shape'][:2]) != (height, width):
            raise ValueError(f'Training sample does not match pseudo image {image_id}: {name}')
        boxes = self.boxes[image_id].to(reference)
        boxes = scale_boxes(boxes, meta['scale_factor'])
        if meta['flip']:
            boxes = bbox_flip(boxes, meta['img_shape'], meta['flip_direction'])
        return boxes


@OVD.register_module()
class ErpBaronKD(BaronKD):
    def __init__(self, use_pseudo_boxes=False, pseudo_box_file=None, pseudo_score_thr=0.0,
                 pseudo_train_ann_file=None, boxes_cache=None, **kwargs):
        super().__init__(boxes_cache=boxes_cache, **kwargs)
        self.pseudo_boxes = None
        if use_pseudo_boxes:
            train_ann = pseudo_train_ann_file or (boxes_cache or {}).get('json_path')
            self.pseudo_boxes = ErpPseudoBoxBank(pseudo_box_file, train_ann, pseudo_score_thr)

    def _sample_topk_proposals(self, proposals_per_image):
        selected = super()._sample_topk_proposals(proposals_per_image)
        if self.pseudo_boxes is None:
            return selected
        boxes = self.pseudo_boxes.for_sample(proposals_per_image.metainfo, selected.bboxes)
        # A retained pseudo region has unit objectness inside BARON, as in the fusion runs.
        selected = self._add_gt_boxes(selected, boxes)
        selected.set_metainfo(dict(pseudo_candidates=len(boxes)))
        return selected

    def get_losses(self, pseudo_words, sampling_results, *args, **kwargs):
        losses = super().get_losses(pseudo_words, sampling_results, *args, **kwargs)
        if self.pseudo_boxes is not None:
            count = sum(result.pseudo_candidates for result in sampling_results)
            losses['pseudo_candidates'] = pseudo_words.new_tensor(count, dtype=torch.float32)
        return losses
