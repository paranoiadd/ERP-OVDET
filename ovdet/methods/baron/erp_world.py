"""Optional inference-only transfer of multiview scores onto BARON proposals."""

import json
from pathlib import Path

import torch
from mmdet.structures.bbox import bbox_overlaps, scale_boxes
from torch import nn


class ErpWorldFusion(nn.Module):
    def __init__(self, classes, novel_ids, prediction_file, min_iou=0.5, single_view_weight=0.9):
        super().__init__()
        if not (0 < min_iou <= 1 and 0 < single_view_weight <= 1):
            raise ValueError('Invalid overlap threshold or single-view weight')
        self.min_iou = min_iou
        data = json.loads(Path(prediction_file).read_bytes())
        info = data.get('info', {})
        if (info.get('role') != 'inference_only' or info.get('teacher') != 'YOLO-World'
                or info.get('vocabulary') != list(classes)):
            raise ValueError('Expected an inference-only cache with the detector vocabulary')
        self.predictions = {}
        for name, image in data['predictions'].items():
            height, width = image['shape']
            rows = []
            for detection in image['detections']:
                cat_id = detection['category_id']
                if cat_id not in novel_ids:
                    continue
                x, y, w, h = detection['bbox']
                score = detection['score']
                if not (0 <= x < x + w <= width + .001 and 0 <= y < y + h <= height + .001
                        and 0 <= score <= 1):
                    raise ValueError(f'Invalid teacher prediction for {name}')
                if len(set(detection['views'])) < 2:
                    score *= single_view_weight
                rows.append([x, y, x + w, y + h, score, cat_id - 1])
            self.predictions[name] = ((height, width), torch.tensor(
                rows, dtype=torch.float32).reshape(-1, 6))

    @torch.no_grad()
    def forward(self, roi_head, image, meta, predictions, proposals):
        name = Path(meta['img_path'].replace('\\', '/')).name
        expected, teacher = self.predictions[name]
        if tuple(meta['ori_shape'][:2]) != expected or meta.get('flip', False):
            raise ValueError(f'Expected the unflipped validation image {name} with shape {expected}')
        if not len(teacher) or not len(predictions):
            return predictions.scores

        scores = predictions.scores.float().clone()
        teacher = teacher.to(device=scores.device)
        boxes = scale_boxes(teacher[:, :4], meta['scale_factor'])
        iou = bbox_overlaps(predictions.bboxes.float(), boxes)
        # Only the original detector's decoded coordinates can reach NMS. A
        # teacher detection without a corresponding BARON box cannot create one.
        support = (iou * teacher[:, 4]).masked_fill(iou < self.min_iou, 0)
        votes, match = support.max(1)
        foreground = scores[:, :-1].sum(1)
        objectness = proposals.get('scores', foreground).float()
        votes *= 0.8 + 0.2 * torch.maximum(foreground, objectness).clamp(0, 1).sqrt()
        rows = torch.arange(len(predictions), device=scores.device)
        labels = teacher[match, 5].long()
        scores[rows, labels] = torch.maximum(scores[rows, labels], votes)
        return scores
