"""Crop the detection branch before resize. The BARON distillation branch stays global."""
import json
from pathlib import Path
import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS, MODELS
from mmdet.structures.bbox import HorizontalBoxes
from mmengine.structures import InstanceData
from ovdet.models.detectors.erp_transfer import ErpTransferDetector
from ovdet.methods.baron.erp_regions import select_regions
from geometry import Window, canonical_short


def training_window(width,height,focus,zoom,wrap):
    """Use a broad jitter range so small cues are not always at the patch center."""
    w,h=round(width/zoom),round(height/zoom)
    if focus is None:
        left=np.random.randint(width if wrap else width-w+1)
        top=np.random.randint(height-h+1)
    else:
        x0,y0,x1,y1=focus
        left=round((x0+x1)/2-w*np.random.uniform(.18,.82))
        top=round((y0+y1)/2-h*np.random.uniform(.18,.82))
    if not wrap:
        left=max(0,min(width-w,left))
    top=max(0,min(height-h,top))
    return Window(int(left),int(top),w,h,width,height,wrap)


def make_table(source,novel_ids):
    table={}
    ids=set(novel_ids)
    for r in json.loads(Path(source).read_bytes())['annotations']:
        if r['category_id'] not in ids:
            continue
        views=set(r.get('views',[]))
        if r['score']<(.18 if len(views)>=2 else .35):
            continue
        x,y,w,h=r['bbox']
        table.setdefault(r['image_id'],[]).append((x,y,x+w,y+h))
    return {k:np.asarray(rows,dtype=np.float32) for k,rows in table.items()}


@TRANSFORMS.register_module()
class ErpSmallWindow(BaseTransform):
    def __init__(self,world_file,novel_ids,prob=.50,region='focus',cyclic=True,zooms=(2,3)):
        if region not in ('focus','uniform','belt','base') or not 0<=prob<=1:
            raise ValueError('crop policy')
        self.prob=prob
        self.region=region
        self.cyclic=cyclic
        self.zooms=zooms
        self.teacher=make_table(world_file,novel_ids)

    def transform(self,results):
        results['erp_window']=()
        if np.random.rand()>=self.prob:
            return results
        img=results['img']
        height,width=img.shape[:2]
        if tuple(results['ori_shape'][:2])!=(height,width):
            raise RuntimeError('place training crops before resize')
        boxes=results['gt_bboxes']
        if isinstance(boxes,HorizontalBoxes):
            original=boxes.tensor.cpu().numpy()
        else:
            original=np.asarray(boxes)
        if not isinstance(results['gt_bboxes_labels'],np.ndarray):
            raise TypeError('unexpected label type')
        ann=self.teacher.get(results['img_id'],np.zeros((0,4),dtype=np.float32))
        human=original[canonical_short(original,width,height)<32]
        candidates=ann[canonical_short(ann,width,height)<32]
        point=None
        if self.region in ('focus','base'):
            # Prefer an unseen-class candidate, with Base boxes as fallback.
            pool=candidates if (self.region=='focus' and len(candidates)) else human
            if not len(pool):
                return results
            point=pool[np.random.randint(len(pool))]
        if self.region=='belt':
            px=np.random.uniform(0,width)
            point=[px,height*.5,px,height*.5]
        wrap=self.cyclic and width==2*height
        zoom=int(self.zooms[np.random.randint(len(self.zooms))])
        crop=training_window(width,height,point,zoom,wrap)
        projected,visible=crop.project(original)
        keep=(visible>=.50)&(np.min(projected[:,2:]-projected[:,:2],axis=1)>=2)
        _,teacher_fraction=crop.project(ann)
        if not keep.any() and not (teacher_fraction>=.80).any():
            return results
        results['img']=crop.extract(img)
        results['img_shape']=results['img'].shape[:2]
        results['gt_bboxes']=HorizontalBoxes(projected[keep]) if isinstance(boxes,HorizontalBoxes) else projected[keep]
        for k in ('gt_bboxes_labels','gt_ignore_flags'):
            if k in results:
                results[k]=results[k][keep]
        # Keep ori_shape for verifying the training identity. The pseudo bank needs
        # both crop and resize, in the same order as the human boxes.
        results['erp_window']=(crop.x,crop.y,crop.width,crop.height,crop.cyclic)
        return results


def project_teacher(bank,meta,device,dtype,revised=None):
    key=meta['img_id']
    name,h,w=bank.images[key]
    if tuple(meta['ori_shape'][:2])!=(h,w) or Path(meta['img_path']).name!=Path(name).name:
        raise ValueError('teacher/image mismatch')
    x,y,cw,ch,wrap=meta['erp_window']
    crop=Window(x,y,cw,ch,w,h,wrap)
    boxes,fraction=crop.project(bank.boxes[key].numpy())
    keep=fraction>=.80
    attributes=bank.attributes[key][torch.as_tensor(keep)].to(device)
    xyxy=torch.as_tensor(boxes[keep],device=device,dtype=dtype)
    sx,sy=meta['scale_factor']
    xyxy*=xyxy.new_tensor([sx,sy,sx,sy])
    if meta.get('flip',False):
        if meta['flip_direction']!='horizontal':
            raise ValueError('unsupported flip direction')
        xyxy[:,[0,2]]=meta['img_shape'][1]-xyxy[:,[2,0]]
    rows=InstanceData(bboxes=xyxy,scores=attributes[:,0],support=attributes[:,1],
                      labels=attributes[:,2].long(),erp_crop=attributes[:,3].bool())
    if revised is not None:
        rows.revised_score=revised[torch.as_tensor(keep)].to(device)
    return rows


@MODELS.register_module()
class ErpTinyDetector(ErpTransferDetector):
    def _regions(self,sample):
        meta=sample.metainfo
        if not meta.get('erp_window'):
            return super()._regions(sample)
        human=sample.gt_instances.bboxes
        pred=project_teacher(self.bank,meta,human.device,human.dtype)
        pred=pred[self.allowed_labels[pred.labels]]
        return select_regions(pred,human,sample.img_shape,**self.selection)

    def det_loss(self,x,batch_data_samples):
        losses=super().det_loss(x,batch_data_samples)
        windows=[s.get('erp_window',()) for s in batch_data_samples]
        losses['zoom_samples']=x[0].new_tensor(sum(bool(w) for w in windows),dtype=torch.float32)
        losses['zoom_wrap']=x[0].new_tensor(sum(bool(w) and (w[0]<0 or w[0]+w[2]>s.ori_shape[1])
            for w,s in zip(windows,batch_data_samples)),dtype=torch.float32)
        return losses
