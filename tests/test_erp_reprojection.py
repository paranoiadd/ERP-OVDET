import math
from types import SimpleNamespace

import torch
from mmcv.ops import roi_align

from ovdet.methods.baron.erp_reprojection import project_teacher_crops


def test_teacher_pixels_boxes_and_planar_fallback():
    height, width, size = 128, 256, 33
    y, x = torch.meshgrid((torch.arange(height) + 0.5) / height,
                          (torch.arange(width) + 0.5) / width, indexing='ij')
    # A periodic coordinate texture lets us decode the original ERP location
    # after bilinear interpolation, including on both sides of the seam.
    image = torch.stack(((2 * math.pi * x).sin(), (2 * math.pi * x).cos(), y))
    padded = torch.full((3, 156, 300), 1e4)
    padded[:, :height, :width] = image
    spans = torch.tensor([[55., 17., 92., 52.], [0., 0., 255., 127.],
                          [0., 53., 16., 72.], [0., 1., 24., 11.]])
    box = torch.tensor([[.1, .1, .5, .5], [.4, .4, .9, .9]])
    repeats = [2, 1, 1, 1]
    sequences = [box, box.flip(0), box, box, box]

    def run(data, group_spans, seqs, orig_shape):
        sample = SimpleNamespace(img_shape=(height, width), ori_shape=orig_shape)
        crops, boxes, stats = project_teacher_crops(
            data[None], [group_spans], [sample], [repeats], [seqs], size)
        return crops[0], boxes[0], stats

    crops, boxes, stats = run(padded, spans, sequences, (height, width))
    assert stats['teacher_tangent_groups'].item() == 3
    assert stats['teacher_planar_groups'].item() == 1
    assert torch.equal(boxes[0], boxes[1].flip(0))
    tangent_groups = [0, 2, 3]
    for group, sequence in [(0, 0), (2, 3), (3, 4)]:
        sin_lon, cos_lon, y = crops[group]
        x = (torch.atan2(sin_lon, cos_lon) / (2 * math.pi)).remainder(1.) * width
        y = y * height
        x1, y1, x2, y2 = spans[group].tolist()
        for original, projected in zip(sequences[sequence], boxes[sequence]):
            rect = (original * torch.tensor([x2 - x1, y2 - y1] * 2)
                    + torch.tensor([x1, y1] * 2))
            rows, cols = ((x >= rect[0]) & (x <= rect[2])
                          & (y >= rect[1]) & (y <= rect[3])).nonzero(as_tuple=True)
            assert len(rows)
            decoded = torch.stack((cols.min(), rows.min(), cols.max(), rows.max())) + 0.5
            assert torch.allclose(decoded / size, projected, atol=2 / size)

    def mirror(boxes, w):
        return torch.stack((w - boxes[:, 2], boxes[:, 1],
                            w - boxes[:, 0], boxes[:, 3]), dim=1)

    flipped = padded.clone()
    flipped[:, :height, :width] = image.flip(-1)
    flip_crops, flip_boxes, _ = run(flipped, mirror(spans, width),
                                    [mirror(seq, 1) for seq in sequences], (height, width))
    assert torch.allclose(crops[tangent_groups], flip_crops[tangent_groups].flip(-1), atol=1e-4)
    for seq, mirrored in zip(boxes, flip_boxes):
        assert torch.allclose(seq, mirror(mirrored, 1), atol=1e-5)

    planar, planar_boxes, stats = run(padded, spans, sequences, (2048, 3840))
    rois = torch.cat((torch.zeros_like(spans[:, :1]), spans), dim=1)
    expected = roi_align(padded[None], rois, (size, size), 1.0, 2, 'avg', True)
    assert stats['teacher_tangent_groups'].item() == 0
    assert torch.equal(planar, expected)
    assert torch.equal(crops[1], expected[1])
    assert all(torch.equal(x, y) for x, y in zip(planar_boxes, sequences))
