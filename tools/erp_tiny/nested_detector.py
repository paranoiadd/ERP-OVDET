"""One image decode, one shared detector, nested fields of view at 1x, 2x and 3x."""
import time

from mmcv.transforms import BaseTransform
from mmengine.dataset import Compose
from mmengine.structures import InstanceData
from mmdet.registry import MODELS, TRANSFORMS

from ovdet.models.detectors.erp_transfer import ErpTransferDetector
from box_vote import load_models
from deploy import ErpPairDetector, array
from nested import PROFILES, fuse
from student_prior import CALIBRATED, SELECTION, adjust as adjust_prior, load_prior, reconsider
from quality import load_table
from size_policy import SIZES


def configure(cfg, job, folder):
    key = job['profile']
    options = {}
    if key in CALIBRATED:
        _, proof = load_prior(key,folder.parent)
        options.update(prior_key=key,prior_folder=str(folder.parent),prior_proof=proof)
        key = CALIBRATED[key].parent
    policy = PROFILES[key]
    options['profile'] = key
    if policy.boxes:
        path = folder.parent/'box_models.json'
        _, digest = load_models(path)
        options.update(box_mode='flat',box_path=str(path),box_digest=digest)
    if policy.scores:
        path = folder.parent/'quality.json'
        _, digest = load_table(path)
        options.update(quality='repeat',quality_path=str(path),quality_digest=digest)
    cfg.model.type = 'ErpNestedDetector'
    cfg.model.pair_options = options
    cfg.test_dataloader.batch_size = 1
    cfg.test_dataloader.dataset.pipeline = [
        dict(type='LoadImageFromFile',backend_args=None),
        dict(type='ErpNestedScale',profile=key)]


@TRANSFORMS.register_module()
class ErpNestedScale(BaseTransform):
    def __init__(self, profile):
        self.policy = PROFILES[profile]
        meta = ('img_id','img_path','ori_shape','img_shape')
        self.native = Compose([dict(type='Resize',scale=SIZES['native'],keep_ratio=True),
                               dict(type='PackDetInputs',meta_keys=meta+('scale_factor',))])
        self.pack = Compose([dict(type='PackDetInputs',meta_keys=meta)])

    def transform(self, results):
        fields = {k:results[k] for k in ('img','img_id','img_path','img_shape','ori_shape')}
        out = self.native(fields.copy())
        h, w = fields['ori_shape'][:2]
        for k, spec in enumerate(self.policy.specs(w,h)):
            out['detail'+str(k)] = spec.pack(fields,self.pack)
        return out


@MODELS.register_module()
class ErpNestedDetector(ErpPairDetector):
    def __init__(self,pair_options,**kwargs):
        super().__init__(pair_options=pair_options,**kwargs)
        if 'prior_key' in pair_options:
            self.sector_prior, self.sector_proof = load_prior(
                pair_options['prior_key'],pair_options['prior_folder'],pair_options['prior_proof'])

    def test_step(self, data):
        start = time.perf_counter()
        policy = PROFILES[self.pair_options['profile']]
        if len(data['inputs'])!=1:
            raise ValueError('one source panorama per batch')
        coarse = self.data_preprocessor(dict(inputs=data['inputs'],data_samples=data['data_samples']),False)
        sample = ErpTransferDetector.predict(self,coarse['inputs'],coarse['data_samples'])[0]
        h, w = sample.ori_shape[:2]
        i = int(sample.img_id)
        base = sample.pred_instances
        raw = [array(base)]
        specs = policy.specs(w,h)
        if i in self.pair_choices or {k for k in data if k.startswith('detail')} != {
                'detail'+str(k) for k in range(len(specs))}:
            raise ValueError('unexpected panorama or detail count')
        self.pair_choices[i] = [s.geometry for s in specs]
        midpoint = time.perf_counter()
        for k, spec in enumerate(specs):
            # The model sees one view at a time. Keep only the decoded boxes between passes.
            local = self.data_preprocessor(data['detail'+str(k)],False)
            pred = ErpTransferDetector.predict(self,local['inputs'],local['data_samples'])[0]
            boxes, record = spec.export(pred,array(pred.pred_instances),i)
            record[:,1] = k
            self.window_records.append(record)
            raw.append(boxes)
            del local, pred
        stop = time.perf_counter()
        model, quality = getattr(self,'box_model',None), getattr(self,'quality_coef',None)
        key = self.pair_options.get('prior_key')
        if key in SELECTION:
            det = reconsider(key,self.sector_prior,raw,w,h,model,quality,zero_based=True)
        else:
            det = fuse(policy,raw,w,h,model,quality)
            if key in CALIBRATED:
                det = adjust_prior(self.sector_prior,det,raw[0],w,h,zero_based=True)
        sample.pred_instances = InstanceData(bboxes=base.bboxes.new_tensor(det[:,2:]),
                                             scores=base.scores.new_tensor(det[:,1]),
                                             labels=base.labels.new_tensor(det[:,0]))
        finish = time.perf_counter()
        self.pair_times.append([i,midpoint-start,stop-midpoint,finish-stop])
        return [sample]
