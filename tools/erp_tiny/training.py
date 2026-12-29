"""Matched warm-start and SoCo training ablations with native validation."""
import copy
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

from mmengine.hooks import Hook
import torch
import crop  # registers the detection-only transforms
from crop_sources import CROSSED, choose as crop_banks, verify as verify_crop_banks
from worker import load

OPTIONS={
    'control':dict(),
    'latitude':dict(latitude='lat_native'),
    'latitude_half':dict(latitude='lat_native',probability=.5),
    'latitude_mild':dict(latitude='lat_mild'),
    'dense_latitude':dict(latitude='lat_native',dense=True),
    'dense_latitude_mild':dict(latitude='lat_mild',dense=True),
    'dense_latitude_half':dict(latitude='lat_native',probability=.5,dense=True),
    'recover':dict(recover=True),
    'dense_recover':dict(recover=True,dense=True),
    'high':dict(high=True),
    'assign':dict(assign=True),
    'detail':dict(detail=True),
    'dense_detail':dict(detail=True,dense=True),
    'dense_detail_focus':dict(detail=True,dense=True,region='focus'),
    'random':dict(region='uniform',cyclic=False),
    'flat':dict(region='focus',cyclic=False),
    'focus':dict(region='focus'),
    'belt':dict(region='belt'),
    'micro':dict(dense=True,micro=True),
    'micro_focus':dict(dense=True,micro=True,region='focus'),
    'micro_recover':dict(dense=True,micro=True,recover=True),
    'dense':dict(dense=True),
    'dense_focus':dict(dense=True,region='focus'),
    'dense_high':dict(dense=True,high=True),
    'dense_mix':dict(dense=True,high=True,region='focus'),
    'dense_assign':dict(dense=True,assign=True),
    'mix':dict(high=True,region='focus'),
}
OPTIONS.update({'fresh_'+name:dict(mode,scratch=True) for name,mode in OPTIONS.items()})
OPTIONS.update({name:dict(dense=True,region='focus') for name in CROSSED})
OPTIONS.update({'dense_bag_'+name:dict(dense=True,bag=name) for name in ('tight','context','shift')})
for _source in ('teacher','micro'):
    for _mode in ('size','views','sphere','shuffled','views50'):
        for _branch in ('cls','reg','both'):
            _key='dense' if _source=='teacher' else 'micro'
            OPTIONS[f'{_key}_weight_{_mode}_{_branch}']=dict(
                dense=True, micro=_source=='micro', region='focus', weight=(_source,_mode,_branch))
ROOT=Path(__file__).resolve().parents[2]


def configure(cfg,job,folder):
    options=OPTIONS[job['config']]
    steps=job['steps']
    smoke=job['action']=='smoke'
    if options.get('scratch'):
        if job['source']!='soco' or Path(cfg.load_from)!=ROOT/'checkpoints/res50_fpn_soco_star_400.pth':
            raise ValueError('SoCo initialization required')
    else:
        # Finetune without restoring the finished 90k scheduler. All arms use the same restart.
        cfg.optim_wrapper.optimizer.lr=.00015
        warm=min(250,max(1,steps//10))
        cfg.param_scheduler=[
            dict(type='LinearLR',start_factor=.1,by_epoch=False,begin=0,end=warm),
            dict(type='MultiStepLR',by_epoch=False,begin=0,end=steps,
                 milestones=[int(.7*steps),int(.9*steps)],gamma=.3)]
    cfg.train_cfg.max_iters=steps
    if options.get('scratch') and steps!=90000:
        raise ValueError('the fresh schedule must run 90000 steps')
    cfg.train_cfg.val_interval=10000 if options.get('scratch') else steps
    original_file=cfg.model.world_file
    if options.get('dense'):
        producer=folder.parent/('micro' if options.get('micro') else 'teacher')
        result=load(producer/'done.json')
        asset=producer/'teacher.json'
        if options.get('micro'):
            parent=load(folder.parent/'teacher/done.json')
            if (result['job']['profile']!='micro_views' or result['images']!=2865 or
                    result['parent_sha256']!=parent['teacher_sha256'] or
                    result['input_sha256']!=parent['input_sha256'] or not load(asset)['info']['micro_complete']):
                raise ValueError('incomplete or unrelated small-box teacher export')
        if sha256(asset.read_bytes()).hexdigest()!=result['teacher_sha256']:
            raise ValueError('teacher export was changed')
        cfg.model.world_file=str(asset)
    if options.get('detail'):
        from detail_rpn import configure as configure_detail
        configure_detail(cfg)
    if options.get('assign'):
        # Tiny ground truths often cannot reach even 0.3 IoU with a 32px P2 anchor.
        # Only one best anchor is added per unmatched target. Keep the original anchor sizes.
        cfg.model.train_cfg.rpn.assigner.min_pos_iou=.08
        cfg.model.train_cfg.rpn.assigner.gt_max_assign_all=False
    cfg.model.type='ErpTinyDetector'
    if options.get('weight'):
        from weighted_detector import configure as configure_weight
        configure_weight(cfg,options['weight'])
    if options.get('bag'):
        from small_bags import configure as configure_bags
        configure_bags(cfg,options['bag'],steps)
    pipeline=copy.deepcopy(cfg.train_dataloader.dataset.datasets[0].pipeline)
    if options.get('high'):
        scales=[(1600,900),(1792,1008),(1920,1080),(2048,1152)]
        resize,=[t for t in pipeline if t['type']=='RandomChoiceResize']
        resize.scales=scales
    if options.get('recover'):
        import frame_dataset  # registers ErpSupportedDataset
        resize,=[t for t in pipeline if t['type']=='RandomChoiceResize']
        source=cfg.train_dataloader.dataset.datasets[0]
        if source.type!='CocoDataset' or options.get('region'):
            raise ValueError('recover only full training images in the detection branch')
        source.type='ErpSupportedDataset'
        source.support_options=dict(teacher=cfg.model.world_file, novel_ids=cfg.novel_ids,
                                    selection=cfg.model.selection, scales=resize.scales)
    if options.get('region'):
        assert pipeline[1].type=='LoadAnnotations' and pipeline[2].type=='RandomChoiceResize'
        crop_file=cfg.model.world_file
        if job['config'] in CROSSED:
            cfg.model.world_file,crop_file=crop_banks(job['config'],original_file,crop_file)
        pipeline.insert(2,dict(type='ErpSmallWindow',world_file=crop_file,novel_ids=cfg.novel_ids,
                               region=options['region'],cyclic=options.get('cyclic',True),
                               prob=1. if smoke else .5,zooms=(2,3)))
        pipeline[-1].det_batch.meta_keys=('img_id','img_path','ori_shape','img_shape','scale_factor',
                                            'flip','flip_direction','erp_window')
    if options.get('latitude'):
        from latitude_training import configure as configure_latitude
        configure_latitude(cfg,pipeline,options['latitude'],options.get('probability',1.))
    cfg.train_dataloader.dataset.datasets[0].pipeline=pipeline
    cfg.default_hooks.logger.interval=1 if smoke else 50
    if smoke:
        cfg.val_cfg=None
        cfg.val_dataloader=None
        cfg.val_evaluator=None
        cfg.default_hooks.checkpoint=None
    else:
        if options.get('scratch'):
            cfg.default_hooks.checkpoint=dict(type='CheckpointHook',by_epoch=False,interval=10000,
                max_keep_ckpts=2,save_last=True,save_best='Novel/bbox_mAP_50',rule='greater',
                save_optimizer=True,save_param_scheduler=True)
        else:
            cfg.default_hooks.checkpoint=dict(type='CheckpointHook',by_epoch=False,interval=steps,
                max_keep_ckpts=1,save_last=True,save_best=None,save_optimizer=True,save_param_scheduler=True)
        cfg.val_evaluator[1].outfile_prefix=str(folder/'predictions')


def record_validation(folder,step,steps,scores):
    """Keep all intermediate detections for size audits, even when checkpoints rotate."""
    if not (0 < step <= steps and step%10000==0) or len(scores)!=12:
        raise ValueError('invalid validation event')
    path=folder/'predictions.bbox.json'
    raw=path.read_bytes()
    entry=dict(step=int(step),scores=scores,predictions_sha256=sha256(raw).hexdigest())
    if step<steps:
        dst=folder/'curve'/f'iter_{step}.bbox.json.gz'
        dst.parent.mkdir(exist_ok=True)
        with dst.open('xb') as stream:
            stream.write(gzip.compress(raw,compresslevel=3,mtime=0))
    return entry


def train(runner,job,folder):
    from resume90 import segments, history
    parent, offset = segments(job)
    sources=verify_crop_banks(job['config'],runner.cfg,folder.parent) if job['config'] in CROSSED else {}
    class Monitor(Hook):
        def __init__(self):
            self.scores={}
            self.curve=history(folder.parent/parent,offset) if offset else []
            self.updates=0
            self.handle=None
            self.first_scale=None
            self.last_scale=None
        def counted(self,optimizer,args,kwargs):
            self.updates+=1
        def before_train(self,runner):
            if runner.iter!=offset:
                raise RuntimeError('unexpected initial training step')
            opt=runner.optim_wrapper
            self.handle=opt.optimizer.register_step_post_hook(self.counted)
            scaler=getattr(opt,'loss_scaler',None)
            if scaler is not None:
                self.first_scale=float(scaler.get_scale())
        def after_train(self,runner):
            self.handle.remove()
            scaler=getattr(runner.optim_wrapper,'loss_scaler',None)
            if scaler is not None:
                self.last_scale=float(scaler.get_scale())
        def after_val_epoch(self,runner,metrics=None):
            self.scores={k:float(v) for k,v in metrics.items() if '/bbox_mAP' in k}
            if OPTIONS[job['config']].get('scratch'):
                self.curve.append(record_validation(folder,runner.iter,job['steps'],self.scores))
    watch=Monitor()
    runner.register_hook(watch)
    runner.train()
    steps=job['steps']
    smoke=job['action']=='smoke'
    files=list(folder.glob('*/vis_data/scalars.json'))
    if len(files)!=1:
        raise RuntimeError('expected a single log')
    logs=[json.loads(l) for l in files[0].read_bytes().splitlines() if l.strip()]
    opt=[r for r in logs if 'loss' in r]
    if not opt or opt[-1]['step']!=steps or any(not math.isfinite(v) for r in opt for k,v in r.items() if 'loss' in k):
        raise RuntimeError('incomplete steps or nonfinite loss')
    counters={k:round(sum(float(row.get(k,0)) for row in opt)/len(opt),6)
              for k in ('world_positive_boxes','world_positive_rois','protected_rois','zoom_samples','zoom_wrap')}
    if OPTIONS[job['config']].get('region') and not counters['zoom_samples']:
        raise RuntimeError('crop not triggered')
    if not 0<watch.updates<=steps-offset:
        raise RuntimeError('no verified optimizer updates')
    result=dict(counters=counters,loss=opt[-1]['loss'],log_rows=len(opt),optimizer_updates=watch.updates,
                skipped_steps=steps-offset-watch.updates,scale_start=watch.first_scale,scale_end=watch.last_scale)
    result.update(sources)
    if OPTIONS[job['config']].get('weight'):
        from weighted_detector import verify as verify_weight
        result['weight_stats']=verify_weight(runner.model)
        source=OPTIONS[job['config']]['weight'][0]
        result['supervision_sha256']=load(folder.parent/source/'done.json')['teacher_sha256']
    if OPTIONS[job['config']].get('bag'):
        from small_bags import verify as verify_bags
        result['bag_stats']=verify_bags(runner.model)
        result['supervision_sha256']=load(folder.parent/'teacher/done.json')['teacher_sha256']
    if OPTIONS[job['config']].get('micro'):
        result['supervision_sha256']=load(folder.parent/'micro/done.json')['teacher_sha256']
    if offset:
        result.update(continued_from=parent,update_count_from_iter=offset)
    if OPTIONS[job['config']].get('latitude'):
        result['mapped_train_images']=runner.model.mapped_images
        if not runner.model.mapped_images or (OPTIONS[job['config']].get('probability',1.)==1.
                                              and runner.model.mapped_images!=steps):
            raise RuntimeError('unexpected number of warped images')
    if OPTIONS[job['config']].get('recover'):
        data=runner.train_dataloader.dataset.datasets[0]
        result.update(recovered_ids=data.recovered, detection_images=len(data))
        if not data.recovered:
            raise RuntimeError('no recovered frames')
    if not smoke:
        if OPTIONS[job['config']].get('scratch'):
            if [v['step'] for v in watch.curve]!=list(range(10000,steps+1,10000)):
                raise RuntimeError('incomplete validation history')
            result['curve']=watch.curve
        if len(watch.scores)!=12 or not counters['world_positive_rois']:
            raise RuntimeError('missing validation or missing teacher samples')
        path=folder/f'iter_{steps}.pth'
        last=Path((folder/'last_checkpoint').read_text().strip())
        if last.resolve()!=path.resolve() or path.stat().st_size<10**8:
            raise RuntimeError('checkpoint reference')
        h=sha256()
        with path.open('rb') as stream:
            for buf in iter(lambda:stream.read(1<<22),b''):
                h.update(buf)
        result.update(checkpoint=path.name,checkpoint_sha256=h.hexdigest(),scores=watch.scores,
                      predictions_sha256=sha256((folder/'predictions.bbox.json').read_bytes()).hexdigest())
    return result
