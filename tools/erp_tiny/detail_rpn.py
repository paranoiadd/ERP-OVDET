"""Retain the five trained RPN levels and add P2 outputs for 8 and 16 pixel anchors."""
import copy
import math

from torch import nn
from torch.nn import functional as F
from mmdet.registry import MODELS

from ovdet.models.dense_heads.rpn_head import DetachRPNHead


def configure(cfg):
    head=cfg.model.rpn_head
    assert head.type=='DetachRPNHead'
    priors=head.anchor_generator
    assert tuple(priors.scales)==(8,) and tuple(priors.strides)==(4,8,16,32,64)
    # Three anchor sizes at a single P2 grid. Each output still has the
    # original three aspect ratios. There is no change to proposal budgets.
    head.type='ErpDetailRPNHead'
    priors.strides=[4,4,4,8,16,32,64]
    priors.base_sizes=[1,2,4,8,16,32,64]


@MODELS.register_module()
class ErpDetailRPNHead(DetachRPNHead):
    def _init_layers(self):
        super()._init_layers()
        if len(self.rpn_cls)!=3 or self.cls_out_channels!=1:
            raise ValueError('requires the original single-logit BARON RPN')
        self.detail_cls=nn.ModuleList([copy.deepcopy(self.rpn_cls[2]) for _ in range(2)])
        self.detail_reg=nn.ModuleList([copy.deepcopy(self.rpn_reg) for _ in range(2)])

    def _load_from_state_dict(self,state_dict,prefix,*args,**kwargs):
        # When loading a five-level detector, reuse only its last convs. Give
        # the two extra scales lower initial odds to limit false positives on
        # large objects. A trained detail checkpoint always takes precedence.
        if prefix+'rpn_cls.2.weight' in state_dict:
            extra=[k for k in state_dict if k.startswith(prefix+'detail_')]
            if not extra:
                for i,penalty in enumerate((math.log(4),math.log(2))):
                    for branch,original in (('cls','rpn_cls.2'),('reg','rpn_reg')):
                        for name in ('weight','bias'):
                            value=state_dict[prefix+original+'.'+name].clone()
                            if branch=='cls' and name=='bias':
                                value-=penalty
                            state_dict[prefix+f'detail_{branch}.{i}.{name}']=value
            elif len(extra)!=8:
                raise ValueError('incomplete detail RPN checkpoint')
        super()._load_from_state_dict(state_dict,prefix,*args,**kwargs)

    def forward(self,feats):
        if len(feats)!=5:
            raise ValueError('expected a P2 to P6 backbone')
        f=F.relu(self.rpn_conv(feats[0]))
        # Preserve the stop-gradient used by the existing BARON objectness path.
        semantic=self.rpn_cls[1](self.rpn_cls[0](f.detach()))
        scores=[layer(semantic) for layer in self.detail_cls]+[self.rpn_cls[2](semantic)]
        shifts=[layer(f) for layer in self.detail_reg]+[self.rpn_reg(f)]
        for feature in feats[1:]:
            cls,reg=self.forward_single(feature)
            scores.append(cls)
            shifts.append(reg)
        return scores,shifts
