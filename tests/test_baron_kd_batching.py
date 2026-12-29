from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from ovdet.methods.baron.baron_kd import BaronKD, split_kept_words
from ovdet.methods.baron.utils import repeat_crops_and_get_att_mask
from ovdet.models.vlms.clip.image_encoder import CLIPViT


@pytest.mark.parametrize('use_attn_mask,reuse,encoded_crops', [
    (False, False, 5), (False, True, 3), (True, True, 5),
])
def test_crop_batching_preserves_permutation_order(use_attn_mask, reuse, encoded_crops):
    torch.manual_seed(23)
    encoder = CLIPViT(input_resolution=32, patch_size=8, width=32,
                      layers=2, heads=4, output_dim=16).eval()
    crops = [torch.randn(2, 3, 32, 32), torch.randn(1, 3, 32, 32)]
    repeats = [[2, 1], [2]]
    left = torch.tensor([[0., 0., .5, 1.]])
    right = torch.tensor([[.5, 0., 1., 1.]])
    boxes = [[left, right, left], [right, left]]
    images, masks = zip(*(repeat_crops_and_get_att_mask(
        pixels, counts, regions, num_heads=4, grid_size=4, use_attn_mask=use_attn_mask)
        for pixels, counts, regions in zip(crops, repeats, boxes)))
    with torch.no_grad():
        expected = encoder.encode_image(torch.cat(images), normalize=True, return_tokens=True,
                                        attn_masks=torch.cat(masks) if use_attn_mask else None)
    with patch.object(encoder, 'encode_image', wraps=encoder.encode_image) as encode:
        actual = BaronKD._encode_clip_crops(
            SimpleNamespace(use_attn_mask=use_attn_mask, reuse_clip_crops=reuse),
            crops, repeats, boxes, encoder)
        assert encode.call_args.args[0].shape[0] == encoded_crops
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, rtol=1e-4, atol=1e-5)


def test_kept_word_batching_preserves_inputs_and_gradients():
    words = torch.arange(5 * 3 * 2, dtype=torch.float32).reshape(5, 3, 2).requires_grad_()
    masks = torch.tensor([[True, False, True], [False, True, False], [True, True, True],
                          [True, False, False], [False, True, True]])
    groups = [2, 1, 2]
    expected = [seq.flatten(0, 1)[mask.flatten()]
                for seq, mask in zip(words.split(groups), masks.split(groups))]
    expected_counts = [mask.sum(-1).tolist() for mask in masks.split(groups)]
    actual, counts = split_kept_words(words, masks, groups)
    assert counts == expected_counts
    for value, reference in zip(actual, expected):
        assert torch.equal(value, reference)
    expected_grad, = torch.autograd.grad(sum(seq.square().sum() for seq in expected), words)
    actual_grad, = torch.autograd.grad(sum(seq.square().sum() for seq in actual), words)
    assert torch.equal(actual_grad, expected_grad)
