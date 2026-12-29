"""Cache pre-RoI proposals without changing the detector or consulting labels."""
from hashlib import sha256

import numpy as np


class ProposalCache:
    def __init__(self,folder,mapper=None):
        self.mapper=mapper
        self.folder=folder
        self.rows={}
        self.wrapper=None

    def start(self,head):
        if self.wrapper is not None:
            raise RuntimeError('proposal cache already active')
        self.rows.clear()
        original=head.predict

        def record(features,samples,*args,**kwargs):
            result=original(features,samples,*args,**kwargs)
            if kwargs.get('rescale',False) or (args and args[0]):
                raise ValueError('expected network coordinates')
            for sample,p in zip(samples,result):
                key=int(sample.img_id)
                if key in self.rows:
                    raise ValueError('proposal replay needs exactly one view per image')
                sx,sy=sample.metainfo['scale_factor']
                boxes=p.bboxes
                if hasattr(boxes,'tensor'):
                    boxes=boxes.tensor
                raw=boxes.detach().float().cpu().numpy()
                a=raw/np.array([sx,sy,sx,sy],dtype=np.float32)
                score=p.scores.detach().float().cpu().numpy()
                if self.mapper is not None:
                    a,valid=self.mapper(sample,raw)
                    a=a[valid].astype(np.float32)
                    score=score[valid]
                self.rows[key]=np.column_stack([a,score])[:1000]
            return result

        self.wrapper=record
        self.original=original
        head.predict=record

    def stop(self,head):
        if head.predict is not self.wrapper:
            raise RuntimeError('proposal cache lost its binding')
        head.predict=self.original
        self.wrapper=None

    def finish(self,head):
        self.stop(head)
        if not self.rows:
            return
        order=sorted(self.rows)
        lengths=[len(self.rows[k]) for k in order]
        path=self.folder/'proposals.npz'
        np.savez_compressed(path,ids=np.asarray(order,dtype=np.int64),
                            offsets=np.cumsum([0]+lengths),boxes=np.concatenate([self.rows[k] for k in order]))
        self.rows.clear()

    def information(self):
        path=self.folder/'proposals.npz'
        return {'proposals_sha256':sha256(path.read_bytes()).hexdigest()} if path.exists() else {}

class ViewStageCache:
    """Opt-in observation of the nested detector. The normal test result is always returned unchanged."""
    stages = ('rpn','decoded','wide','kept')

    def __init__(self,model,folder):
        self.head = model.rpn_head
        self.bbox = model.roi_head.bbox_head
        self.path = folder/'view_stages.npz'
        self.rows = []
        self.original = None

    @staticmethod
    def array(value):
        if hasattr(value,'tensor'):
            value = value.tensor
        if hasattr(value,'detach'):
            value = value.detach().float().cpu().numpy()
        return np.asarray(value)

    @classmethod
    def pack(cls,instances,meta,rescaled,stage):
        """Restore every box to ERP coordinates. Do not suppress boxes touching a strip edge."""
        boxes = cls.array(instances.bboxes).astype(np.float32,copy=True)
        scores = cls.array(instances.scores)
        n = len(boxes)
        if boxes.shape!=(n,4) or n>1000:
            raise ValueError('expected class-agnostic detector with at most 1000 boxes')
        if stage=='decoded':
            if scores.ndim!=2 or len(scores)!=n or scores.shape[1] not in (71,72):
                raise ValueError('expected one score per foreground class and an optional background')
            labels = scores[:,:71].argmax(1)+1
            scores = scores[np.arange(n),labels-1]
        elif stage=='rpn':
            labels = np.zeros(n)
        else:
            labels = cls.array(instances.labels)+1
        if scores.shape!=(n,) or labels.shape!=(n,):
            raise ValueError('different counts')
        if not rescaled:
            sx,sy = meta['scale_factor']
            if not np.isfinite([sx,sy]).all() or min(sx,sy)<=0.:
                raise ValueError('invalid resize')
            boxes /= np.asarray([sx,sy,sx,sy],np.float32)
        strip = meta.get('strip_geometry')
        height,width = meta['ori_shape'][:2]
        if strip is not None:
            if height!=strip[1] or list(meta['img_shape'][:2])!=[strip[3],strip[2]]:
                raise ValueError('inconsistent strip metadata')
            boxes[:,[1,3]] += strip[0]
        if (not np.isfinite(boxes).all() or not np.isfinite(scores).all() or
                np.any(boxes[:,2:]<boxes[:,:2]) or (labels<0).any() or (labels>71).any()):
            raise ValueError('invalid observation')
        return np.column_stack((boxes,scores,labels)).astype(np.float32,copy=False)

    @staticmethod
    def identity(meta):
        return int(meta['img_id']),tuple(int(x) for x in meta.get('strip_geometry',()))

    def __enter__(self):
        from copy import deepcopy
        if self.original is not None or self.rows or self.path.exists():
            raise ValueError('choose a fresh probe directory')
        rpn = self.head.predict
        decode = self.bbox._predict_after_normalize_cls_score
        self.original = rpn,decode
        self.local_methods = ('predict' in vars(self.head),'_predict_after_normalize_cls_score' in vars(self.bbox))

        def record_rpn(features,samples,*args,**kwargs):
            result = rpn(features,samples,*args,**kwargs)
            if len(samples)!=1 or len(result)!=1 or kwargs.get('rescale',False) or (args and args[0]):
                raise ValueError('expected single network-coordinate RPN output')
            meta = samples[0].metainfo
            self.rows.append(dict(key=self.identity(meta),rpn=self.pack(result[0],meta,False,'rpn')))
            return result

        def record_decode(roi,scores,bbox_pred,img_meta,rescale=False,rcnn_test_cfg=None):
            # Preserve the exact detector output, including its post-NMS ordering.
            final = decode(roi,scores,bbox_pred,img_meta,rescale=rescale,rcnn_test_cfg=rcnn_test_cfg)
            if rcnn_test_cfg is None:
                return final
            if not self.rows or self.rows[-1]['key']!=self.identity(img_meta) or 'decoded' in self.rows[-1]:
                raise ValueError('cannot associate bbox head with one RPN view')
            if rcnn_test_cfg.max_per_img!=100:
                raise ValueError('expected the original 100-slot detector')
            expanded = deepcopy(rcnn_test_cfg)
            expanded.max_per_img = 1000
            raw = decode(roi,scores,bbox_pred,img_meta,rescale=rescale,rcnn_test_cfg=None)
            wide = decode(roi,scores,bbox_pred,img_meta,rescale=rescale,rcnn_test_cfg=expanded)
            record = self.rows[-1]
            for stage,value in (('decoded',raw),('wide',wide),('kept',final)):
                record[stage] = self.pack(value,img_meta,rescale,stage)
            if not np.array_equal(record['kept'],record['wide'][:100]):
                raise ValueError('detection prefix changed in the diagnostic re-decode')
            return final

        self.head.predict = record_rpn
        self.bbox._predict_after_normalize_cls_score = record_decode
        return self

    def __exit__(self,exc_type,exc_val,traceback):
        for obj,key,old,local in zip((self.head,self.bbox),('predict','_predict_after_normalize_cls_score'),
                                     self.original,self.local_methods):
            if local:
                setattr(obj,key,old)
            else:
                delattr(obj,key)
        self.original = None

    def finish(self,choices):
        if self.original is not None or not self.rows:
            raise ValueError('missing or still-active observation')
        expected = {(int(i),tuple(s)) for i,shapes in choices.items() for s in [[],*shapes]}
        found = [r['key'] for r in self.rows]
        if len(found)!=len(expected) or set(found)!=expected:
            raise ValueError('one observation required per actual view')
        arrays = dict(views=np.array([[i,*(s if s else (-1,0,0,0))] for i,s in found],np.int64))
        for stage in self.stages:
            batches = []
            for r in self.rows:
                if stage not in r and len(r['rpn']):
                    raise ValueError('missing decoded proposals')
                batches.append(r.get(stage,np.empty((0,6),np.float32)))
            arrays[stage+'_offsets'] = np.cumsum([0]+[len(x) for x in batches],dtype=np.int64)
            arrays[stage] = np.concatenate(batches)
        self.rows.clear()
        with self.path.open('xb') as f:
            np.savez_compressed(f,**arrays)
        return dict(view_stages_sha256=sha256(self.path.read_bytes()).hexdigest(),
                    view_stages=len(found),view_stage_counts={k:len(arrays[k]) for k in self.stages})
