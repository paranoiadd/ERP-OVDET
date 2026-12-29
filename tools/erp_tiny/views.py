"""Inference over a latitude band. The original frame survives the pipeline unscaled."""
import numpy as np
import torch
import torch.nn.functional as F
from mmcv.ops import batched_nms
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmengine.structures import InstanceData
from ovdet.models.detectors.erp_transfer import ErpTransferDetector
from geometry import windows

PROFILES = {
    'flat2': dict(zoom=2,cyclic=False),
    'belt2': dict(zoom=2),
    'pad2': dict(zoom=2,blank_context=True),
    'visible2': dict(zoom=2,min_visible=.8),
    'flat3': dict(zoom=3,cyclic=False),
    'belt3': dict(zoom=3),
    'belt4': dict(zoom=4),
    'tall2': dict(zoom=2,band=1.),
    'roll2': dict(zoom=2,offset=.5),
}


def configure(cfg,job,folder):
    options=PROFILES[job['profile']]
    cfg.model.type='ErpBandDetector'
    cfg.model.band_options=options.copy()
    # The detector must see the original pixels, not an upsampled 1333-wide image.
    cfg.test_dataloader.dataset.pipeline=[
        dict(type='LoadImageFromFile',backend_args=None),
        dict(type='PackDetInputs',meta_keys=('img_id','img_path','ori_shape','img_shape'))]
    cfg.test_dataloader.batch_size=1


@MODELS.register_module()
class ErpBandDetector(ErpTransferDetector):
    def __init__(self,band_options,**kwargs):
        super().__init__(**kwargs)
        self.band_options=band_options
        self.window_records=[]

    def predict(self,batch_inputs,batch_data_samples,rescale=True):
        if not rescale or len(batch_data_samples)!=1:
            raise ValueError('ERP band evaluation requires native coordinates and one image')
        sample=batch_data_samples[0]
        h,w=sample.metainfo['ori_shape'][:2]
        if tuple(sample.metainfo['img_shape'][:2])!=(h,w):
            raise ValueError('resize before slicing would discard original detail')
        out=[]
        layout={k:v for k,v in self.band_options.items() if k in ('zoom','band','cyclic','offset')}
        for i,win in enumerate(windows(w,h,**layout)):
            if getattr(self,'active_windows',None) is not None and i not in self.active_windows:
                continue
            x,y=win.x,win.y
            strip=batch_inputs[:,:,y:y+win.height,:w]
            if x<0 or x+win.width>w:
                columns=torch.arange(x,x+win.width,device=strip.device).remainder(w)
                view=strip.index_select(-1,columns)
                if self.band_options.get('blank_context'):
                    # Zero means the normalization mean. Keep view center and width fixed.
                    pos=torch.arange(x,x+win.width,device=strip.device)
                    view=view.masked_fill((pos<0)|(pos>=w),0)
            else:
                view=strip[:,:,:,x:x+win.width]
            # Use the exact nominal full-image scale for every tile of one panorama.
            scale=self.band_options['zoom']*min(1333/w,800/h)
            th,tw=int(win.height*scale+.5),int(win.width*scale+.5)
            view=F.interpolate(view,size=(th,tw),mode='bilinear',align_corners=False)
            view=F.pad(view,(0,(-tw)%32,0,(-th)%32))
            meta=dict(img_id=sample.img_id,img_path=sample.img_path,ori_shape=(win.height,win.width),
                      img_shape=(th,tw),pad_shape=tuple(view.shape[-2:]),
                      batch_input_shape=tuple(view.shape[-2:]),scale_factor=(tw/win.width,th/win.height),
                      flip=False,flip_direction=None)
            local=DetDataSample(metainfo=meta)
            pred=super().predict(view,[local],rescale=True)[0].pred_instances
            xyxy,mask=win.restore(pred.bboxes.detach().cpu().numpy(),margin=2/scale,
                                  min_visible=self.band_options.get('min_visible'))
            keep=torch.as_tensor(mask,device=view.device)
            restored=InstanceData(bboxes=pred.bboxes.new_tensor(xyxy)[keep],
                                  labels=pred.labels[keep],scores=pred.scores[keep])
            out.append(restored)
            # Fused metrics alone cannot distinguish a better view from extra compute.
            # Cache decoded geometry only, so equal-budget policies can be replayed.
            packed=np.empty((len(restored),8),dtype=np.float32)
            packed[:,0]=sample.img_id
            packed[:,1]=i
            packed[:,2]=restored.labels.cpu().numpy()+1
            packed[:,3]=restored.scores.cpu().numpy()
            packed[:,4:]=xyxy[mask]
            self.window_records.append(packed)
        pooled=InstanceData.cat(out)
        if len(pooled):
            det,indices=batched_nms(pooled.bboxes,pooled.scores,pooled.labels,self.test_cfg.rcnn.nms)
            pooled=pooled[indices[:self.test_cfg.rcnn.max_per_img]]
        return self.add_pred_to_datasample(batch_data_samples,[pooled])
