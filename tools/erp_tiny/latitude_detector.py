"""One forward pass, with a smooth center band and exact monotone inverse."""
import torch
from mmcv.transforms import BaseTransform
from mmdet.registry import MODELS, TRANSFORMS

from latitude import LatitudeMap
from ovdet.models.detectors.erp_transfer import ErpTransferDetector


PROFILES={
    'lat_native':dict(factor=4/3,mode='focus'),
    'lat_mild':dict(factor=1.2,mode='focus',core=.28,transition=.14,ratio=1/1.2**2),
    'lat_focus':dict(factor=2.,mode='focus'),
    'lat_flat':dict(factor=2.,mode='flat'),
    'lat_cut':dict(factor=2.,mode='cut'),
}


@TRANSFORMS.register_module()
class ErpLatitudeResize(BaseTransform):
    def __init__(self,options):
        self.options=options.copy()

    def transform(self,results):
        h,w=results['ori_shape'][:2]
        mapping=LatitudeMap(w,h,**self.options)
        results['img']=mapping.resample(results['img'])
        oh,ow=mapping.shape
        results['img_shape']=(oh,ow)
        # Upstream image meta expects two scales, but a constant vertical
        # factor cannot invert this transform. The detector inverts it below.
        results['scale_factor']=(ow/w,oh/h)
        return results


@MODELS.register_module()
class ErpLatitudeDetector(ErpTransferDetector):
    def __init__(self,latitude_options,**kwargs):
        super().__init__(**kwargs)
        self.latitude_options=latitude_options

    def project_proposals(self,sample,boxes):
        h,w=sample.ori_shape[:2]
        return LatitudeMap(w,h,**self.latitude_options).restore(boxes)

    def predict(self,batch_inputs,batch_data_samples,rescale=True):
        if not rescale:
            raise ValueError('return original-pixel detections')
        result=super().predict(batch_inputs,batch_data_samples,rescale=False)
        for sample in result:
            h,w=sample.ori_shape[:2]
            mapping=LatitudeMap(w,h,**self.latitude_options)
            if tuple(sample.img_shape[:2])!=mapping.shape:
                raise ValueError('wrong projection metadata')
            pred=sample.pred_instances
            boxes,valid=mapping.restore(pred.bboxes.detach().cpu().numpy())
            mask=torch.as_tensor(valid,device=pred.bboxes.device)
            kept=pred[mask]
            kept.bboxes=pred.bboxes.new_tensor(boxes[valid])
            sample.pred_instances=kept
        return result


def configure(cfg,job,folder):
    opts=PROFILES[job['profile']].copy()
    cfg.model.type='ErpLatitudeDetector'
    cfg.model.latitude_options=opts
    cfg.test_dataloader.batch_size=1
    cfg.test_dataloader.dataset.pipeline=[
        dict(type='LoadImageFromFile',backend_args=None),
        dict(type='ErpLatitudeResize',options=opts),
        dict(type='PackDetInputs',meta_keys=('img_id','img_path','ori_shape','img_shape','scale_factor'))]
