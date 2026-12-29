"""Train the detection branch in the same latitude coordinates used at test time."""
import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmdet.registry import MODELS, TRANSFORMS
from mmdet.structures.bbox import HorizontalBoxes

from crop import ErpTinyDetector
from latitude import LatitudeMap
from latitude_detector import PROFILES
from ovdet.methods.baron.erp_regions import select_regions


def mapping_for(height, width, profile):
    options = PROFILES[profile]
    if options['mode'] != 'focus':
        raise ValueError('the training warp must be invertible on the entire image')
    return LatitudeMap(width, height, **options)


@TRANSFORMS.register_module()
class ErpLatitudeTrain(BaseTransform):
    def __init__(self, profile, probability, original):
        if not 0 < probability <= 1:
            raise ValueError('invalid warp probability')
        self.profile = profile
        self.probability = probability
        self.original = TRANSFORMS.build(original)

    def transform(self, results):
        results['erp_latitude'] = ''
        if self.probability < 1 and np.random.rand() >= self.probability:
            return self.original(results)
        h, w = results['ori_shape'][:2]
        if (h, w) != tuple(results['img'].shape[:2]) or 'scale_factor' in results:
            raise ValueError('latitude resampling must be the first geometric operation')
        mapping = mapping_for(h, w, self.profile)
        results['img'] = mapping.resample(results['img'])
        oh, ow = mapping.shape
        boxes = results['gt_bboxes']
        coords = boxes.tensor.numpy() if isinstance(boxes, HorizontalBoxes) else np.asarray(boxes)
        projected = mapping.project(coords).astype(np.float32)
        results['gt_bboxes'] = HorizontalBoxes(projected) if isinstance(boxes, HorizontalBoxes) else projected
        results.update(img_shape=mapping.shape, scale_factor=(ow/w, oh/h), erp_latitude=self.profile)
        return results


def project_regions(bank, meta, reference):
    """Fetch the validated original pixels. Project edges before any horizontal flip."""
    mapping = mapping_for(*meta['ori_shape'][:2], meta['erp_latitude'])
    if tuple(meta['img_shape'][:2]) != mapping.shape:
        raise ValueError('wrong projected image shape')
    original = dict(meta, scale_factor=(1., 1.), img_shape=meta['ori_shape'], flip=False)
    regions = bank.regions_for_sample(original, torch.empty((0,4), dtype=torch.float32))
    coords = mapping.project(regions.bboxes.numpy())
    if meta.get('flip', False):
        if meta['flip_direction'] != 'horizontal':
            raise ValueError('expected horizontal flip')
        coords[:, [0,2]] = mapping.shape[1] - coords[:, [2,0]]
    regions.bboxes = torch.as_tensor(coords, dtype=reference.dtype)
    return regions.to(reference.device)


@MODELS.register_module()
class ErpLatitudeTrainDetector(ErpTinyDetector):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mapped_images = 0

    def _regions(self, sample):
        if not sample.get('erp_latitude', ''):
            return super()._regions(sample)
        gt = sample.gt_instances.bboxes
        regions = project_regions(self.bank, sample.metainfo, gt)
        valid = regions[self.allowed_labels[regions.labels]]
        return select_regions(valid, gt, sample.img_shape, **self.selection)

    def det_loss(self, x, batch_data_samples):
        self.mapped_images += sum(bool(s.get('erp_latitude','')) for s in batch_data_samples)
        return super().det_loss(x, batch_data_samples)


def configure(cfg, pipeline, profile, probability):
    if (pipeline[1].type != 'LoadAnnotations' or pipeline[2].type != 'RandomChoiceResize'
            or pipeline[3].type != 'RandomFlip' or cfg.model.type != 'ErpTinyDetector'):
        raise ValueError('unexpected detection pipeline')
    cfg.model.type = 'ErpLatitudeTrainDetector'
    pipeline[2] = dict(type='ErpLatitudeTrain', profile=profile,
                       probability=probability, original=pipeline[2])
    pipeline[-1].det_batch.meta_keys = ('img_id','img_path','ori_shape','img_shape','scale_factor',
                                        'flip','flip_direction','erp_latitude')
