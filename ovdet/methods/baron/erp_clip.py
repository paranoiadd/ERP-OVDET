"""Object-level CLIP transfer and optional, bounded-cost proposal rescoring."""

import math

import torch
from mmcv.ops import nms, roi_align
from mmdet.structures.bbox import bbox2roi
from torch import nn
from torch.nn import functional as F

from ovdet.models.vlms.clip.utils import tokenize_dynamic


def context_boxes(boxes, meta, context, geometry):
    height, width = meta['img_shape'][:2]
    orig_h, orig_w = meta['ori_shape'][:2]
    centers = (boxes[:, 2:] + boxes[:, :2]) * 0.5
    sizes = boxes[:, 2:] - boxes[:, :2]
    pad = 0
    if geometry and orig_w == 2 * orig_h:
        # Match the local angular spans. Bound the correction near the poles so
        # a tiny object is not swallowed by context from across the panorama.
        latitude = math.pi * (centers[:, 1] / height - 0.5)
        scale = torch.stack([latitude.cos().clamp_min(0.35),
                             torch.ones_like(latitude)], dim=1)
        span = (sizes * scale).amax(dim=1, keepdim=True)
        sizes = torch.minimum(span / scale, sizes * 2.0)
        pad = width // 4
    radius = sizes * (0.5 * context)
    lower = torch.maximum(centers - radius, boxes.new_tensor([-pad, 0]))
    upper = torch.minimum(centers + radius, boxes.new_tensor([width + pad, height]))
    offset = boxes.new_tensor([pad, 0])
    return torch.cat([lower + offset, upper + offset], dim=1), pad


@torch.no_grad()
def crop_features(roi_head, inputs, metas, boxes, context, geometry, chunk_size=32):
    encoder = roi_head.clip.image_encoder
    processor = roi_head.baron_kd.clip_data_preprocessor
    images = processor(dict(inputs=inputs))['inputs']
    size = encoder.input_resolution
    features = []
    for image, meta, regions in zip(images, metas, boxes):
        if not len(regions):
            continue
        height, width = meta['img_shape'][:2]
        image = image[None, :, :height, :width].contiguous()
        windows, pad = context_boxes(regions.float(), meta, context, geometry)
        if pad:
            # Wrap the unpadded ERP, excluding the detector's batch padding.
            image = F.pad(image, (pad, pad, 0, 0), mode='circular')
        for chunk in windows.split(chunk_size):
            crops = roi_align(image, bbox2roi([chunk]).to(image.dtype),
                              (size, size), 1.0, 2, 'avg', True)
            features.append(encoder.encode_image(crops, normalize=True).float())
    return torch.cat(features, dim=0)


def region_distillation(roi_head, x, inputs, samples, regions, *, context, geometry,
                        temperature=0.07, relation_weight=0.25):
    boxes = [item.bboxes for item in regions]
    rois = bbox2roi(boxes)
    if not len(rois):
        return x[0].flatten()[0].float() * 0
    teacher = crop_features(roi_head, inputs, [s.metainfo for s in samples],
                            boxes, context, geometry)
    extractor = roi_head.bbox_roi_extractor
    features = extractor(x[:extractor.num_inputs], rois)
    words = roi_head.bbox_head.vision_to_language(features)
    encoder = roi_head.clip.text_encoder
    mask = words.new_ones(len(words), words.shape[1] + 2)
    text, ends = encoder.prepare_pseudo_text_tensor(words, mask)
    student = encoder.encode_pseudo_text(text, ends, normalize=True).float()

    # Nearby objects can share a class. Use the teacher's similarity distribution
    # instead of forcing every other crop to be a negative.
    cosine = 1 - (student * teacher).sum(-1)
    log_prob = F.log_softmax((student @ teacher.T).float() / temperature, dim=1)
    target = F.softmax((teacher @ teacher.T).float() / temperature, dim=1)
    relation = F.kl_div(log_prob, target, reduction='none').sum(1)
    weights = torch.cat([item.scores for item in regions])
    return ((cosine + relation_weight * relation) * weights).sum() / weights.sum().clamp_min(1)


class ErpClipFusion(nn.Module):
    """Rescore a small set of distinct RoIs before the detector's normal NMS."""

    def __init__(self, classes, novel_ids, topk=64, context=1.35, geometry=True,
                 clip_weight=0.75, logit_scale=80.0, nms_iou=0.6):
        super().__init__()
        if topk <= 0 or not 0 <= clip_weight <= 1 or context < 1 or logit_scale <= 0:
            raise ValueError('Invalid CLIP fusion budget, context, weight or logit scale')
        self.topk = topk
        self.context = context
        self.geometry = geometry
        self.clip_weight = clip_weight
        self.logit_scale = logit_scale
        self.nms_iou = nms_iou
        templates = ('a photo of the {}.', 'a close-up photo of the {}.',
                     'a photo of a small {}.', 'a photo of a large {}.')
        prompts = [template.format(name.replace('_', ' ')) for name in classes
                   for template in templates]
        self.register_buffer('tokens', tokenize_dynamic(prompts), persistent=False)
        self.register_buffer('text_features', None, persistent=False)
        self.register_buffer('novel', torch.tensor(
            [i + 1 in novel_ids for i in range(len(classes))]), persistent=False)

    @torch.no_grad()
    def forward(self, roi_head, image, meta, predictions, proposals):
        if not len(predictions) or self.clip_weight == 0:
            return predictions.scores
        if self.text_features is None:
            # BARON's Attn12 classifier operates *before* ln_final and text_projection.
            # A CLIP image crop must be matched to the projected text embeddings.
            text = roi_head.clip.text_encoder.encode_text(self.tokens, normalize=True)
            text = text.float().reshape(len(self.novel), -1, text.shape[-1])
            self.text_features = F.normalize(text.mean(dim=1), dim=-1)

        boxes = predictions.bboxes.float()
        scores = predictions.scores.float().clone()
        foreground = scores[:, :-1].sum(1)
        objectness = proposals.get('scores', foreground).float()
        rank = torch.maximum(objectness, foreground)
        valid = ((boxes[:, 2:] - boxes[:, :2]).amin(1) >= 4).nonzero().flatten()
        if not len(valid):
            return scores
        _, keep = nms(boxes[valid], rank[valid], self.nms_iou)
        keep = valid[keep[:self.topk]]
        crops = crop_features(roi_head, image[None], [meta], [boxes[keep]],
                              self.context, self.geometry)
        prior = (self.logit_scale * (crops @ self.text_features.T)).softmax(-1)
        detector = scores[keep, :-1]
        conditional = detector / foreground[keep, None].clamp_min(1e-8)
        mix = self.clip_weight
        fused = prior.pow(mix) * conditional.clamp_min(1e-8).pow(1 - mix)
        fused = fused * rank[keep, None]
        scores[keep, :-1] = torch.where(self.novel, fused, detector)
        return scores
