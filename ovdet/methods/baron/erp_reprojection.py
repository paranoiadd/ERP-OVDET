import math

import torch
import torch.nn.functional as F
from mmcv.ops import roi_align


def _project_bounds(boxes, centers, height, width):
    x1, y1, x2, y2 = boxes.unbind(-1)
    cx, cy = centers.unbind(-1)
    # Within the front hemisphere the y extrema may occur on the central
    # meridian, including between two corners of a constant-latitude edge.
    xs = torch.stack((x1, x2, cx.maximum(x1).minimum(x2)), dim=1)
    ys = torch.stack((y1, y2), dim=1)
    delta = ((xs - cx[:, None]) * (2 * math.pi / width))[:, None, :]
    lat = ((ys / height - 0.5) * math.pi)[:, :, None]
    center_lat = ((cy / height - 0.5) * math.pi)[:, None, None]
    sin_c, cos_c = center_lat.sin(), center_lat.cos()
    cos_lat = lat.cos()
    forward = sin_c * lat.sin() + cos_c * cos_lat * delta.cos()
    right = cos_lat * delta.sin() / forward.clamp_min(1e-6)
    down = (cos_c * lat.sin() - sin_c * cos_lat * delta.cos()) / forward.clamp_min(1e-6)
    bounds = torch.stack((right.amin((1, 2)), down.amin((1, 2)),
                          right.amax((1, 2)), down.amax((1, 2))), dim=1)
    return bounds, forward.amin((1, 2))


def _sample_tangent(image, centers, bounds, size):
    _, height, width = image.shape
    pixel = (torch.arange(size, dtype=torch.float32, device=image.device) + 0.5) / size
    right = bounds[:, 0, None, None] + (bounds[:, 2] - bounds[:, 0])[:, None, None] * pixel[None, None, :]
    down = bounds[:, 1, None, None] + (bounds[:, 3] - bounds[:, 1])[:, None, None] * pixel[None, :, None]
    center_lat = ((centers[:, 1] / height - 0.5) * math.pi)[:, None, None]
    horizontal = center_lat.cos() - down * center_lat.sin()
    delta = torch.atan2(right, horizontal)
    lat = torch.atan2(center_lat.sin() + down * center_lat.cos(),
                      (horizontal.square() + right.square()).sqrt())
    x = (centers[:, 0, None, None] + delta * (width / (2 * math.pi))).remainder(width)
    # One wrapped column on each side supports bilinear interpolation across
    # the seam. Stack grids vertically so the ERP image is sampled only once.
    wrapped = F.pad(image[None].float(), (1, 1, 0, 0), mode='circular')
    grid = torch.stack((2 * (x + 1) / (width + 2) - 1, 2 * lat / math.pi), dim=-1)
    crops = F.grid_sample(wrapped, grid.reshape(1, -1, size, 2),
                          padding_mode='border', align_corners=False)
    return crops[0].reshape(image.size(0), -1, size, size).transpose(0, 1)


def _planar_crops(image, boxes, size):
    rois = torch.cat((torch.zeros_like(boxes[:, :1]), boxes), dim=1)
    return roi_align(image[None].contiguous().float(), rois, (size, size), 1.0, 2, 'avg', True)


def _teacher_image(image, spans, repeats, boxes_by_seq, size, valid_shape, full_erp):
    spans = spans.float()
    if not full_erp:
        return _planar_crops(image, spans, size), boxes_by_seq, 0, len(spans)
    height, width = valid_shape
    centers = (spans[:, :2] + spans[:, 2:]) * 0.5
    bounds, min_forward = _project_bounds(spans, centers, height, width)
    # A perspective chart becomes unstable near the horizon. For a large
    # bag keep the original ROI and its original box coordinates together.
    tangent = ((spans[:, 2] - spans[:, 0]) <= width * (150.0 / 360.0))
    tangent &= min_forward >= math.cos(math.radians(75))
    tangent &= (bounds[:, 2:] - bounds[:, :2]).amin(dim=1) > 1e-6
    tangent_ids = tangent.nonzero(as_tuple=True)[0]
    planar_ids = (~tangent).nonzero(as_tuple=True)[0]
    crops = spans.new_empty((len(spans), image.size(0), size, size))
    if tangent_ids.numel():
        for ids in tangent_ids.split(16):
            crops[ids] = _sample_tangent(image[:, :height, :width], centers[ids], bounds[ids], size)
    if planar_ids.numel():
        crops[planar_ids] = _planar_crops(image, spans[planar_ids], size)

    lengths = [len(boxes) for boxes in boxes_by_seq]
    seq_groups = [g for g, count in enumerate(repeats) for _ in range(count)]
    box_groups = [g for g, length in zip(seq_groups, lengths) for _ in range(length)]
    group = torch.tensor(box_groups, dtype=torch.long, device=image.device)
    normed = torch.cat(boxes_by_seq).float()
    span_xy = spans[group, :2]
    span_wh = spans[group, 2:] - span_xy
    absolute = normed * span_wh.repeat(1, 2) + span_xy.repeat(1, 2)
    projected, _ = _project_bounds(absolute, centers[group], height, width)
    crop_xy = bounds[group, :2]
    crop_wh = (bounds[group, 2:] - crop_xy).clamp_min(1e-6)
    projected = ((projected - crop_xy.repeat(1, 2)) / crop_wh.repeat(1, 2)).clamp(0, 1)
    teacher_boxes = torch.where(tangent[group, None], projected, normed).split(lengths)
    return crops, teacher_boxes, tangent_ids.numel(), planar_ids.numel()


def project_teacher_crops(images, spans, samples, repeats, boxes_by_seq, size):
    crops, teacher_boxes = [], []
    tangent_groups, planar_groups = 0, 0
    for image, sample, image_spans, counts, boxes in zip(
            images, samples, spans, repeats, boxes_by_seq):
        h, w = sample.img_shape[:2]
        orig_h, orig_w = sample.ori_shape[:2]
        # The detector batch pads right and bottom; sphere coordinates use
        # the valid resized ERP. Horizontal flips already act on pixels/boxes.
        result = _teacher_image(image, image_spans, counts, boxes, size, (h, w),
                                full_erp=(orig_w == 2 * orig_h))
        crop, projected, tangent_count, planar_count = result
        crops.append(crop)
        teacher_boxes.append(projected)
        tangent_groups += tangent_count
        planar_groups += planar_count
    stats = dict(teacher_tangent_groups=images.new_tensor(float(tangent_groups)),
                 teacher_planar_groups=images.new_tensor(float(planar_groups)))
    return crops, teacher_boxes, stats
