"""Inference adapter for equal-budget ERP, cylindrical and perspective views."""
import numpy as np
import torch
import torch.nn.functional as F
from mmcv.ops import batched_nms
from mmengine.structures import InstanceData
from mmdet.structures import DetDataSample
from ovdet.models.detectors.erp_transfer import ErpTransferDetector

from projection import Camera, HEIGHT, WIDTH, VIEWS


def predict(model,inputs,samples):
    sample,=samples
    h,w=sample.ori_shape[:2]
    if tuple(sample.img_shape[:2])!=(h,w) or len(inputs)!=1:
        raise ValueError('need original panorama pixels and a batch of one')
    camera=Camera(w,h,model.pair_options['projection'])
    if not hasattr(model,'projection_grids'):
        model.projection_grids={}
    grids=model.projection_grids
    if camera not in grids:
        if len(grids)>=2:
            grids.clear()
        grids[camera]=torch.as_tensor(camera.sampling_grid(),device=inputs.device,dtype=torch.float32)
    # Sample through the actual first/last columns, never through batch padding.
    original=inputs[:,:,:h,:w].float()
    padded=F.pad(original,(1,1,0,0),mode='circular')
    all_views=F.grid_sample(padded.expand(VIEWS,-1,-1,-1),grids[camera],mode='bilinear',
                            padding_mode='border',align_corners=False)
    chunks=[]
    for idx in range(VIEWS):
        shape=(HEIGHT,WIDTH)
        meta=dict(img_id=sample.img_id,img_path=sample.img_path,ori_shape=shape,img_shape=shape,
                  pad_shape=shape,batch_input_shape=shape,scale_factor=(1.,1.),flip=False,flip_direction=None)
        local=DetDataSample(metainfo=meta)
        pred=ErpTransferDetector.predict(model,all_views[idx:idx+1],[local],rescale=True)[0].pred_instances
        xyxy,valid=camera.restore(pred.bboxes.detach().cpu().numpy(),idx)
        kept=pred[torch.as_tensor(valid,device=inputs.device)]
        kept.bboxes=pred.bboxes.new_tensor(xyxy[valid])
        chunks.append(kept)
        packed=np.empty((len(kept),8),dtype=np.float32)
        packed[:,0],packed[:,1]=sample.img_id,idx
        packed[:,2]=kept.labels.cpu().numpy()+1
        packed[:,3]=kept.scores.cpu().numpy()
        packed[:,4:]=xyxy[valid]
        model.window_records.append(packed)
    pooled=InstanceData.cat(chunks)
    if len(pooled):
        _,inds=batched_nms(pooled.bboxes,pooled.scores,pooled.labels,model.test_cfg.rcnn.nms)
        pooled=pooled[inds[:model.test_cfg.rcnn.max_per_img]]
    return model.add_pred_to_datasample(samples,[pooled])
