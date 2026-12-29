import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from tools.erp_tiny.stability import evidence, rerank, short_side


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.d = np.array([[1., .4, 10., 15., 25., 30.]])
        self.none = self.d[:0]
        self.args = (('native', 'large', 'double'), 2000, 1000)

    def test_source_cannot_support_itself_or_a_different_class(self):
        other = self.d.copy()
        other[0, 0] += 1
        raw = (self.d, self.none, other)
        yes, no = evidence(self.d, raw, *self.args, 'binary')
        self.assertEqual((yes.item(), no.item()), (0., 2.))
        self.assertLess(rerank(self.d, raw, *self.args, 'binary')[0, 1], .4)

    def test_perfect_agreement_counts_other_scales_once(self):
        raw = (self.d, self.d, self.d)
        yes, no = evidence(self.d, raw, *self.args, 'visible')
        self.assertEqual((yes.item(), no.item()), (2., 0.))
        result = rerank(self.d, raw, *self.args, 'visible')
        self.assertGreater(result[0, 1], .4)
        self.assertEqual(self.d[0, 1], .4)

    def test_lower_resolution_absence_of_tiny_box_is_uninformative(self):
        tiny = self.d.copy()
        tiny[0, 4] = 14.
        raw = (self.none, self.none, tiny)
        np.testing.assert_array_equal(rerank(tiny, raw, *self.args, 'visible'), tiny)
        self.assertLess(rerank(tiny, raw, *self.args, 'overlap')[0, 1], .4)
        self.assertAlmostEqual(short_side(tiny[:, 2:], 2000, 1000, 'native')[0], 4 * 1333 / 2000)

    def test_overlapping_ambiguous_match_does_not_give_two_votes(self):
        adjacent = self.d.copy()
        adjacent[0, [2, 4]] += 8.
        both = np.concatenate([self.d, adjacent])
        center = self.d.copy()
        center[0, [2, 4]] += 4.
        yes, no = evidence(both, (self.none, both, center), *self.args, 'binary')
        self.assertEqual((yes.sum(), no.sum()), (1., 3.))
        soft, _ = evidence(both, (self.none, both, center), *self.args, 'overlap')
        self.assertAlmostEqual(soft.sum(), 2. * 11 / 19 - 1.)

    def test_large_box_and_empty_batch(self):
        large = self.d.copy()
        large[0, 4:] += 90.
        raw = (self.none, self.none, large)
        np.testing.assert_array_equal(rerank(large, raw, *self.args, 'visible'), large)
        self.assertEqual(rerank(self.none, raw, *self.args, 'visible').shape, (0, 6))

    def test_fused_coordinates_and_repeat_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            evidence(self.d, [self.none] * 3, *self.args, 'visible')
        with self.assertRaises(ValueError):
            evidence(self.d, [self.d] * 2, ('double', 'double'), 2000, 1000, 'visible')


@unittest.skipUnless(importlib.util.find_spec('mmdet'), 'uses the ERP MMDetection environment')
class OnlineStability(unittest.TestCase):
    def test_actual_test_step_dispatch(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/erp_tiny'))
        self.addCleanup(sys.path.pop, 0)
        import torch
        from mmengine.structures import InstanceData
        from deploy import ErpPairDetector, ErpTransferDetector, PROFILES

        def pred(model, inputs, samples):
            b = inputs[0]
            det = InstanceData(bboxes=torch.tensor([[b,10.,b+15.,25.]]),
                               labels=torch.tensor([0]), scores=torch.tensor([.4]))
            return [SimpleNamespace(pred_instances=det, ori_shape=(1000,2000), img_id=17)]

        def run(method):
            model = SimpleNamespace(pair_options=PROFILES['combo_multi_'+method],
                                    data_preprocessor=lambda data, _: data,
                                    pair_choices={}, pair_times=[], context=None)
            if method.startswith('quality_'):
                from quality import COLUMNS
                model.quality_coef = np.zeros(len(COLUMNS))
                model.quality_coef[COLUMNS.index('repeats')] = .2
            data = dict(inputs=[10.], data_samples=[], detail=dict(inputs=[10.], data_samples=[]),
                        higher=dict(inputs=[14.], data_samples=[]))
            with patch.object(ErpTransferDetector, 'predict', pred):
                out, = ErpPairDetector.test_step(model, data)
            self.assertEqual(model.pair_choices, {17: ['large', 'double']})
            self.assertEqual(out.pred_instances.labels.tolist(), [0])
            return out.pred_instances.scores.item(), out.pred_instances.bboxes.tolist()

        plain, boxes = run('vote')
        binary, same = run('binary')
        overlap, same_again = run('overlap')
        self.assertEqual(boxes, same)
        self.assertEqual(boxes, same_again)
        self.assertGreater(binary, overlap)
        self.assertGreater(overlap, plain)
        quality, same_quality = run('quality_repeat')
        self.assertEqual(same_quality, boxes)
        self.assertGreater(quality, plain)
        self.assertLess(quality, binary)
