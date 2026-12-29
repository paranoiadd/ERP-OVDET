"""Run in the ERP environment on a CPU. No GPU, data or pretrained weights needed."""
import importlib.util
from pathlib import Path
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("mmdet"),"requires the ERP MMDetection environment")
class DetailHead(unittest.TestCase):
    def test_warm_start_and_backward(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools/erp_tiny"))
        self.addCleanup(sys.path.pop,0)
        import torch,ovdet
        from mmdet.utils import register_all_modules
        from mmdet.registry import MODELS
        from mmengine.config import Config
        from mmengine.runner.checkpoint import load_state_dict
        from mmdet.structures import DetDataSample
        from mmengine.structures import InstanceData
        import detail_rpn
        register_all_modules()
        c=Config.fromfile("configs/baron/ov_erp/transfer/world_full.py")
        c.model.rpn_head.train_cfg=c.model.train_cfg.rpn
        c.model.rpn_head.test_cfg=c.model.test_cfg.rpn
        torch.set_num_threads(1)
        torch.manual_seed(3407)
        old=MODELS.build(c.model.rpn_head)
        detail_rpn.configure(c)
        m=MODELS.build(c.model.rpn_head)
        load_state_dict(m,old.state_dict(),strict=True)
        feats=[torch.randn(1,256,32//(2**i),64//(2**i),requires_grad=True) for i in range(5)]
        a,b=old(feats)
        s,d=m(feats)
        assert len(s)==len(d)==7
        for x,y in zip(a+b,s[2:]+d[2:]): torch.testing.assert_close(x,y)
        torch.testing.assert_close(s[0],a[0]-1.386294361)
        assert torch.autograd.grad(s[0].sum(),feats[0],allow_unused=True)[0] is None
        sm=DetDataSample(metainfo=dict(img_id=1,img_shape=(128,256),batch_input_shape=(128,256),pad_shape=(128,256),scale_factor=(1.,1.)))
        sm.gt_instances=InstanceData(bboxes=torch.tensor([[8.,8.,16.,16.],[16.,16.,32.,32.],[54.,31.,120.,97.]]),labels=torch.zeros(3,dtype=torch.int64))
        loss,pred=m.loss_and_predict(feats,[sm],proposal_cfg=c.model.train_cfg.rpn_proposal)
        total=sum(sum(v) for v in loss.values())
        total.backward()
        assert torch.isfinite(total) and len(pred[0])<=1000
        n=MODELS.build(c.model.rpn_head)
        load_state_dict(n,m.state_dict(),strict=True)
        for x,y in zip(m.parameters(),n.parameters()):torch.testing.assert_close(x,y)
        self.assertEqual([round(float(x[1,2]-x[1,0])) for x in m.prior_generator.base_anchors],
                         [8,16,32,64,128,256,512])
        for layer in list(m.detail_cls)+list(m.detail_reg):
            self.assertGreater(layer.weight.grad.abs().sum().item(),0.)


if __name__=="__main__":
    unittest.main()
