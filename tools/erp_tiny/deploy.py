"""End-to-end global + detail inference from one image decode and one detector."""
import time

import numpy as np
from mmcv.transforms import BaseTransform
from mmengine.dataset import Compose
from mmengine.structures import InstanceData
from mmdet.registry import MODELS, TRANSFORMS
from ovdet.models.detectors.erp_transfer import ErpTransferDetector
from fusion import merge
from proposals import ProposalCache
from routing import choose
from size_policy import SIZES
from pair_policy import ADAPTIVE, pick, detector_odds
from consensus import MODES, branches, refine
from box_policy import PROFILES as BOX_PROFILES, adjust as adjust_boxes
from box_vote import load_models as load_box_models
from horizon import PROFILES as STRIPS, layout as strip_layout
from stability import MODES as STABILITY_MODES, rerank
from quality import MODES as QUALITY_MODES, features as quality_features, rank as rank_quality, load_table
from projection import PROFILES as PROJECTIONS, choose_projection
from views import ErpBandDetector, PROFILES as BANDS


PROFILES={
    **BOX_PROFILES, **STRIPS,
    **{k:dict(adaptive='projection',policy='support',projection=m) for k,m in PROJECTIONS.items()},
    **{name:dict(adaptive=mode, policy='support') for name,mode in ADAPTIVE.items()},
    **{'combo_multi_'+mode:dict(adaptive='adjacent',policy='support',consensus=mode) for mode in MODES},
    **{'combo_multi_'+mode:dict(adaptive='adjacent',policy='support',consensus='vote',stability=mode)
       for mode in STABILITY_MODES},
    **{'combo_multi_quality_'+mode:dict(adaptive='adjacent',policy='support',consensus='vote',quality=mode)
       for mode in QUALITY_MODES},
    'combo_multi_joint_odds':dict(adaptive='adjacent',policy='support',consensus='joint',context='odds'),
    'combo_multi_vote_odds':dict(adaptive='adjacent',policy='support',consensus='vote',context='odds'),
    'combo_scene':dict(adaptive='scene',policy='support',align=True,context='odds',consensus='vote'),
    'combo_align':dict(adaptive='triple',policy='support',align=True),
    'combo_align_odds':dict(adaptive='triple',policy='support',align=True,context='odds'),
    'combo15_ctx':dict(scale=(2000,1200),policy='support',context=True),
    'combo15':dict(scale=(2000,1200),policy='support'),
    'combo20':dict(scale=(2666,1600),policy='support'),
    'combo30':dict(scale=(3999,2400),policy='support'),
    'combo15u':dict(scale=(2000,1200),policy='union'),
    'combo20u':dict(scale=(2666,1600),policy='union'),
    'combo30u':dict(scale=(3999,2400),policy='union'),
    'combo15m':dict(scale=(2000,1200),policy='tiny'),
    'combo20m':dict(scale=(2666,1600),policy='tiny'),
    'combo30m':dict(scale=(3999,2400),policy='tiny'),
    'combo_b2':dict(band='belt2',policy='support'),
    'combo_f2':dict(band='flat2',policy='support'),
    'combo_f3':dict(band='flat3',policy='support'),
    'combo_pad2':dict(band='pad2',policy='support'),
    'combo_vis2':dict(band='visible2',policy='support'),
    'combo_b3':dict(band='belt3',policy='support'),
    'combo_b3u':dict(band='belt3',policy='union'),
    'route_rpn':dict(band='belt3',policy='support',selector='rpn'),
    'route_det':dict(band='belt3',policy='support',selector='detections'),
    'route_fixed':dict(band='belt3',policy='support',selector='fixed'),
}
PROFILES['combo_ctx'].update(context=True)
PROFILES['combo_odds'].update(context='odds')
PROFILES['combo_tiles'].update(band='flat2')


@TRANSFORMS.register_module()
class ErpScalePair(BaseTransform):
    def __init__(self,scale=None,adaptive=None,strip=None):
        if strip and (strip not in STRIPS or adaptive is not None or scale is not None):
            raise ValueError("invalid strip view configuration")
        self.strip=strip
        def pipeline(size):
            meta=('img_id','img_path','ori_shape','img_shape')
            ops=[]
            if size:
                ops.append(dict(type='Resize',scale=tuple(size),keep_ratio=True))
                meta+=('scale_factor',)
            return Compose(ops+[dict(type='PackDetInputs',meta_keys=meta)])
        self.coarse=pipeline((1333,800))
        self.detail=pipeline(scale)
        self.adaptive=adaptive
        self.choices={k:pipeline(v) for k,v in SIZES.items()} if adaptive else {}
        if adaptive=='tiles':
            self.choices['flat2']=pipeline(None)
        if adaptive=='projection':
            self.choices['projected']=pipeline(None)

    def transform(self,results):
        # The image is decoded once. Neither branch sees instances or GT boxes.
        fields={k:results[k] for k in ('img','img_id','img_path','img_shape','ori_shape')}
        out=self.coarse(fields.copy())
        if self.strip:
            h,w=fields['ori_shape'][:2]
            out['detail']=strip_layout(w,h,self.strip).pack(fields,self.detail)
        elif self.adaptive:
            h,w=fields['ori_shape'][:2]
            if self.adaptive=='adjacent':
                for key,choice in zip(('detail','higher'),branches(w,h)):
                    out[key]=self.choices[choice](fields.copy())
                return out
            if self.adaptive=='scene':
                choice=pick(w,h,'triple')
                if choice in ('large','double'):
                    # Resize on the CPU in the loader. Only the chosen scale(s)
                    # enter the GPU preprocessor after inspecting the global view.
                    out['higher']=self.choices[branches(w,h)[1]](fields.copy())
            else:
                choice=choose_projection(w,h) if self.adaptive=='projection' else pick(w,h,self.adaptive)
            if choice!='native':
                out['detail']=self.choices[choice](fields.copy())
        else:
            out['detail']=self.detail(fields.copy())
        return out


def configure(cfg,job,folder):
    options=PROFILES[job['profile']].copy()
    if options.get('context'):
        from frozen_context import restore
        prior=folder.parent/'context_all.json'
        _,digest=restore(prior,cfg.model.classes)
        options.update(context_path=str(prior),context_digest=digest)
    if options.get('adaptive')=='scene':
        from scene import restore as load_scene
        path=folder.parent/'scene.json'
        _,digest=load_scene(path,cfg.model.classes)
        options.update(scene_path=str(path),scene_digest=digest)
    if options.get('box_mode'):
        path=folder.parent/'box_models.json'
        _,digest=load_box_models(path)
        options.update(box_path=str(path),box_digest=digest)
    if options.get('quality'):
        path=folder.parent/'quality.json'
        _,digest=load_table(path)
        options.update(quality_path=str(path),quality_digest=digest)
    cfg.model.type='ErpPairDetector'
    cfg.model.pair_options=options
    cfg.test_dataloader.batch_size=1
    cfg.test_dataloader.dataset.pipeline=[
        dict(type='LoadImageFromFile',backend_args=None),
        dict(type='ErpScalePair',scale=options.get('scale'),adaptive=options.get('adaptive'),
             strip=options.get('strip'))]


def array(pred):
    return np.column_stack([pred.labels.detach().cpu().numpy(),
                            pred.scores.detach().float().cpu().numpy(),
                            pred.bboxes.detach().float().cpu().numpy()]).astype(np.float64)


@MODELS.register_module()
class ErpPairDetector(ErpBandDetector):
    def __init__(self,pair_options,**kwargs):
        self.pair_options=pair_options
        band=pair_options.get('band')
        super().__init__(band_options=BANDS[band].copy() if band else {},**kwargs)
        self.context=None
        if pair_options.get('context'):
            from frozen_context import restore
            self.context,self.context_digest=restore(pair_options['context_path'],kwargs['classes'],
                                                      pair_options['context_digest'])
        if pair_options.get('adaptive')=='scene':
            from scene import restore as load_scene
            self.scene,self.scene_digest=load_scene(pair_options['scene_path'],kwargs['classes'],
                                                    pair_options['scene_digest'])
        if pair_options.get('box_mode'):
            models,self.box_digest=load_box_models(pair_options['box_path'])
            if self.box_digest!=pair_options['box_digest']:
                raise ValueError('changed coordinate calibration table')
            self.box_model=models[pair_options['box_mode']]
        if pair_options.get('quality'):
            table,self.quality_digest=load_table(pair_options['quality_path'],pair_options['quality_digest'])
            self.quality_coef=table[pair_options['quality']]
        self.pair_times=[]
        self.pair_choices={}

    def test_step(self,data):
        start=time.perf_counter()
        selector=self.pair_options.get('selector')
        if len(data['inputs'])!=1:
            raise ValueError('one panorama per batch')
        global_data=self.data_preprocessor(dict(inputs=data['inputs'],data_samples=data['data_samples']),False)
        # The RPN callback reads proposals once, then restores the original head.
        cache=ProposalCache(None)
        if selector=='rpn':
            cache.start(self.rpn_head)
        try:
            sample=ErpTransferDetector.predict(self,global_data['inputs'],global_data['data_samples'])[0]
        finally:
            if selector=='rpn':
                cache.stop(self.rpn_head)
        base=sample.pred_instances
        coarse=array(base)
        h,w=sample.ori_shape[:2]
        img_id=int(sample.img_id)
        chosen=self.pair_options.get('band')
        adaptive=self.pair_options.get('adaptive')
        if adaptive:
            if adaptive=='scene':
                decision=self.scene.decide(coarse,w,h,zero_based=True)
                self.pair_choices[img_id]=decision
                if decision=='adjacent':
                    views=branches(w,h)
                    chosen=views[0]
                    adaptive='adjacent'
                else:
                    chosen=decision
            elif adaptive=='adjacent':
                views=branches(w,h)
                chosen=views[0] if views else 'native'
                self.pair_choices[img_id]=list(views)
            else:
                chosen=choose_projection(w,h) if adaptive=='projection' else pick(w,h,adaptive)
                self.pair_choices[img_id]=chosen
            if chosen=='native':
                if 'detail' in data or 'higher' in data:
                    raise ValueError('unexpected second pass')
                self.pair_times.append([img_id,time.perf_counter()-start,0.,0.])
                return [sample]
        if selector:
            choice=choose(img_id,w,h,coarse,cache.rows.get(img_id),selector)
            self.active_windows=choice
            self.pair_choices[img_id]=list(choice)
        midpoint=time.perf_counter()
        def run_detail(key,view):
            local=self.data_preprocessor(data[key],False)
            if view=='projected':
                from projection_detector import predict
            else:
                predict=ErpBandDetector.predict if view in BANDS else ErpTransferDetector.predict
            pred=predict(self,local['inputs'],local['data_samples'])[0]
            strip=self.pair_options.get('strip')
            if strip:
                spec=strip_layout(w,h,strip)
                small,record=spec.export(pred,array(pred.pred_instances),img_id)
                self.window_records.append(record)
                self.pair_choices[img_id]=spec.geometry
                return small
            if pred.img_id!=img_id or tuple(pred.ori_shape[:2])!=(h,w):
                raise ValueError('mismatched original image')
            return array(pred.pred_instances)
        small=run_detail('detail',chosen)
        if adaptive=='adjacent':
            higher=run_detail('higher',views[1])
        stop=time.perf_counter()
        stability=self.pair_options.get('stability')
        quality=self.pair_options.get('quality')
        box_mode=self.pair_options.get('box_mode')
        if box_mode and not adaptive:
            if tuple(self.pair_options.get('scale',()))!=(3999,2400) or stability or quality:
                raise ValueError('expected unmodified 3x scale pair')
            originals=(coarse,small)
            views=('triple',)
        elif stability or quality or box_mode:
            if (stability and (quality or box_mode)) or adaptive!='adjacent' or self.pair_options['consensus']!='vote':
                raise ValueError('calibration requires unmodified source boxes')
            originals=(coarse,small,higher)
        if adaptive=='adjacent':
            small=np.concatenate(refine(small,higher,w,h,views,self.pair_options['consensus']))
        elif self.pair_options.get('align'):
            coarse,small=refine(coarse,small,w,h,('native',chosen),'align')
        if self.context is not None and self.pair_choices.get(img_id)!='adjacent':
            from frozen_context import calibrate
            adjust=detector_odds if self.pair_options['context']=='odds' else calibrate
            small=adjust(self.context,coarse,small)
        det=merge(coarse,small,w,h,self.pair_options['policy'])
        if box_mode:
            det=adjust_boxes(det,originals,('native',*views),w,h,self.box_model,
                             self.quality_coef if quality else None)
        elif stability:
            det=rerank(det,originals,('native',*views),w,h,stability)
        elif quality:
            x=quality_features(det,originals,('native',*views),w,h)
            det=rank_quality(det,x,self.quality_coef)
        sample.pred_instances=InstanceData(bboxes=base.bboxes.new_tensor(det[:,2:]),
                                           scores=base.scores.new_tensor(det[:,1]),
                                           labels=base.labels.new_tensor(det[:,0]))
        finish=time.perf_counter()
        self.pair_times.append([img_id,midpoint-start,stop-midpoint,finish-stop])
        return [sample]
