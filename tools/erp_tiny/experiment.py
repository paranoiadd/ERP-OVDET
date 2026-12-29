"""Execute one approved ERP small-object job. The dispatcher owns card selection."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from gate import validate_job, UUIDS
from worker import cards, dump, load, stamp
REFERENCE=ROOT/'work_dirs/erp_transfer_gpu3_20261218_1000/standard/runs/world_full/seed_3407'
NOTES={
    'soco': (ROOT/'checkpoints/res50_fpn_soco_star_400.pth','076a70e8fc582385b4d9cbbc4316b82786d85c6b4a54ade7089232936bcd6830'),
    'last': (REFERENCE/'iter_90000.pth','3be3c623ad6692d505a6e4b02a34d29881be6613063132a3a0ca507853b59b44'),
    'best': (REFERENCE/'best_Novel_bbox_mAP_50_iter_70000.pth','537ab6b5c38054be9e732df5cfcbf55abf90e56dfdf12219465e120635e2ca1a')}
SCALES={'native':(1333,800),'large':(2000,1200),'double':(2666,1600),'triple':(3999,2400),
        'x2400':(2400,1440),'x3200':(3200,1920),'x1700':(1700,1020)}
SPLIT='data/four_datasets_merge/releases/v2/annotations/val_novel.json'


def checkpoint(source,base):
    if source in NOTES:
        return NOTES[source]
    row=load(base/source/'done.json')
    return base/source/row['checkpoint'],row['checkpoint_sha256']


def clear_training(cfg):
    cfg.merge_from_dict(dict([
        ('model.use_pseudo_rpn',False), ('model.protect_background',False),
        ('model.use_world_labels',False),('model.balance_world',False),
        ('model.world_file',None),('model.region_clip',None),
        ('model.roi_head.ovd_cfg.baron_kd.use_pseudo_boxes',False)]))


def change_resolution(cfg,scale):
    pipeline=cfg.test_dataloader.dataset.pipeline
    resize,=[t for t in pipeline if t['type']=='Resize']
    assert tuple(resize.scale)==(1333,800) and resize.keep_ratio
    resize.scale=scale


def config(job,folder):
    from mmengine.config import Config
    path=ROOT/'configs/baron/ov_erp/transfer/world_full.py'
    cfg=Config.fromfile(str(path))
    cfg.launcher='none'
    cfg.work_dir=str(folder)
    cfg.randomness.seed=job['seed']
    if job['config'].startswith('fresh_')!=(job['source']=='soco'):
        raise ValueError('fresh training must use the SoCo initialization')
    weights,hashval=checkpoint(job['source'],folder.parent)
    if not weights.is_file() or weights.stat().st_size<10**7:
        raise FileNotFoundError(weights)
    actual=hashlib.sha256()
    with weights.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<22),b''):
            actual.update(block)
    if actual.hexdigest()!=hashval:
        raise ValueError('unexpected input checkpoint for '+job['id'])
    cfg.load_from=str(weights)
    if job['action']=='infer':
        clear_training(cfg)
        if job['source'] not in NOTES:
            from training import OPTIONS
            source_job=load(folder.parent/job['source']/'done.json')['job']
            if OPTIONS[source_job['config']].get('detail'):
                from detail_rpn import configure as configure_detail
                configure_detail(cfg)
        cfg.test_evaluator[1].outfile_prefix=str(folder/'predictions')
        if job['profile'] in ('base_probe','base_views'):
            # A training-only cache is independent of the validation evaluator.
            if job['source']!='last' or job['config']!='world_full':
                raise ValueError('calibration expects the fixed reference detector')
            cfg.test_dataloader=cfg.test_cfg=cfg.test_evaluator=None
            cfg.val_dataloader=cfg.val_cfg=cfg.val_evaluator=None
        elif job['profile'] in SCALES:
            change_resolution(cfg,SCALES[job['profile']])
        else:
            if job['profile'].startswith('combo_nested_'):
                from nested_detector import configure
            elif job['profile'].startswith(('combo','route')):
                from deploy import configure
            elif job['profile'].startswith('lat_'):
                from latitude_detector import configure
            else:
                from views import configure
            configure(cfg,job,folder)
    else:
        from training import configure
        configure(cfg,job,folder)
        if 'train_sha' in job:
            from resume90 import configure as resume_training
            resume_training(cfg,job,folder)
            hashval=job['train_sha']
    return cfg,hashval


def run(path):
    job=validate_job(load(path))
    folder=path.parent
    if folder.name!=job['id'] or (folder/'done.json').exists():
        raise ValueError('experiment directory')
    import torch
    expected=os.environ['CUDA_VISIBLE_DEVICES']
    index=UUIDS.index(expected)
    if cards()[index]['state']!='free':
        raise SystemExit(75)
    if torch.cuda.device_count()!=1:
        raise RuntimeError('expected exactly one GPU')
    # Initialize this run's actual CUDA context before importing the rest of
    # the stack. Never launch a second process to occupy the device.
    torch.cuda.set_device(0)
    torch.cuda.init()
    print(stamp(),'CUDA initialized for',job['id'],flush=True)
    if job['config']=='teacher':
        if job['profile'] in ('micro_probe','micro_views'):
            from micro_teacher import build
        else:
            from teacher import build
        if cards()[index]['state'] not in ('own','free'):
            raise SystemExit(75)
        build(folder,job)
        return
    from mmengine.runner import Runner
    from mmengine.hooks import Hook
    from mmdet.utils import register_all_modules
    import ovdet
    register_all_modules(init_default_scope=False)
    cfg,source_hash=config(job,folder)
    # Withdraw if a different account started a job while the libraries were loading.
    if cards()[index]['state'] not in ('own','free'):
        raise SystemExit(75)
    t=time.monotonic()
    runner=Runner.from_cfg(cfg)
    from proposals import ProposalCache
    proposals=ProposalCache(folder,getattr(runner.model,'project_proposals',None))
    class Observe(Hook):
        def before_test_epoch(self,runner):
            if job['profile'] in SCALES or proposals.mapper is not None:
                proposals.start(runner.model.rpn_head)
        def after_test_epoch(self,runner,metrics=None):
            if proposals.wrapper is not None:
                proposals.finish(runner.model.rpn_head)
        def before_val_epoch(self,runner):
            if runner.iter==job['steps']:
                proposals.start(runner.model.rpn_head)
        def after_val_epoch(self,runner,metrics=None):
            if proposals.wrapper is not None:
                proposals.finish(runner.model.rpn_head)
        def write(self,phase,step,outs=None):
            report=dict(phase=phase,step=step,stamp=stamp(),elapsed=round(time.monotonic()-t,2),
                        peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
            if phase=='train' and isinstance(outs,dict):
                for key,v in outs.items():
                    if key=='loss' or key.startswith(('tiny_','world_positive','zoom_')):
                        report[key]=round(float(v),6)
            dump(folder/'progress.json',report)
        def after_test_iter(self,runner,batch_idx,data_batch=None,outputs=None):
            if batch_idx==0 or (batch_idx+1)%100==0:
                self.write('infer',batch_idx+1)
        def after_train_iter(self,runner,batch_idx,data_batch=None,outputs=None):
            if runner.iter<4 or (runner.iter+1)%50==0:
                self.write('train',runner.iter+1,outputs)
        def after_val_iter(self,runner,batch_idx,data_batch=None,outputs=None):
            if batch_idx==0 or (batch_idx+1)%200==0:
                self.write('validate',batch_idx+1)
    runner.register_hook(Observe(),priority='VERY_LOW')
    result=dict(job=job,input_sha256=source_hash,started=stamp(),gpu=index,uuid=expected)
    if job['profile'] in ('base_views','base_probe'):
        from base_views import collect
        result.update(collect(runner,job,folder))
    elif job['action']=='infer':
        if job.get('save')=='view_stages':
            from proposals import ViewStageCache
            if job['profile']!='combo_nested_budget_band_joint' or proposals.mapper is not None:
                raise ValueError('view-stage observation requires the standard nested budget profile')
            with ViewStageCache(runner.model,folder) as observation:
                metrics=runner.test()
            result.update(observation.finish(runner.model.pair_choices))
        else:
            metrics=runner.test()
        if hasattr(runner.model,'pair_times'):
            import numpy as np
            times=np.asarray(runner.model.pair_times,dtype=np.float64)
            if times.shape!=(1228,4) or len(np.unique(times[:,0]))!=len(times):
                raise RuntimeError('incomplete per-image timings')
            dump(folder/'timing.json',dict(fields=['image','global_s','detail_s','merge_s'],
                  samples=times.tolist(),choices=runner.model.pair_choices))
            result['pair_mean_ms']=list(1000*times[20:,1:].mean(axis=0))
            if hasattr(runner.model,'context_digest'):
                result['context_sha256']=runner.model.context_digest
            if hasattr(runner.model,'scene_digest'):
                result['scene_sha256']=runner.model.scene_digest
            if hasattr(runner.model,'box_digest'):
                result['box_sha256']=runner.model.box_digest
            if hasattr(runner.model,'quality_digest'):
                result['calibration_sha256']=runner.model.quality_digest
            if hasattr(runner.model,'sector_proof'):
                result.update(runner.model.sector_proof)
        if getattr(runner.model,'window_records',None):
            import numpy as np
            data=runner.model.window_records
            np.savez_compressed(folder/'windows.npz',rows=np.concatenate(data,axis=0))
            result['windows']=len(data)
            result['windows_sha256']=hashlib.sha256((folder/'windows.npz').read_bytes()).hexdigest()
        path=folder/'predictions.bbox.json'
        scores={key:float(v) for key,v in metrics.items() if '/bbox_mAP' in key}
        if len(scores)!=12 or not path.is_file():
            raise RuntimeError('incomplete validation')
        result.update(scores=scores,predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    else:
        from training import train
        result.update(train(runner,job,folder))
    result.update(proposals.information())
    result.update(ended=stamp(),runtime=round(time.monotonic()-t,3),
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    dump(folder/'done.json',result)
    print('VERIFIED',result,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--job',type=Path,required=True)
    run(ap.parse_args().job)
