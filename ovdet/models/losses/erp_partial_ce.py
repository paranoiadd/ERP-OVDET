"""Partial supervision for training on sparse open-vocabulary teacher labels."""

import math

import torch
from mmdet.registry import MODELS

from .cross_entropy_loss import CustomCrossEntropyLoss


@MODELS.register_module()
class ErpPartialCrossEntropyLoss(CustomCrossEntropyLoss):
    def __init__(self, novel_ids, background_factor=0.1, **kwargs):
        super().__init__(**kwargs)
        if self.use_sigmoid or self.use_mask or self.class_weight is None:
            raise ValueError('Partial supervision requires the weighted softmax head')
        if not (0 < background_factor <= 1):
            raise ValueError('background_factor must be in (0, 1]')
        self.background_id = len(self.class_weight) - 1
        if not novel_ids or any(i < 1 or i > self.background_id for i in novel_ids):
            raise ValueError('Expected one-based foreground category IDs')
        bias = torch.zeros(len(self.class_weight), dtype=torch.float32)
        bias[[i - 1 for i in novel_ids]] = math.log(background_factor)
        self.register_buffer('negative_bias', bias, persistent=False)

    def forward(self, cls_score, label, *args, **kwargs):
        # A missing teacher box is weak evidence against a novel class. Discount
        # those terms in the background denominator, leaving positives unchanged.
        background = (label == self.background_id).unsqueeze(1)
        adjusted = cls_score + background * self.negative_bias.to(cls_score)
        return super().forward(adjusted, label, *args, **kwargs)
