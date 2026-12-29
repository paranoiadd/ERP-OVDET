"""Check training-only calibration, ordering and changes to sampled, positive RoIs."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from tools.erp_tiny.pseudo_weight import (adjust, assign, estimate, examples, FIELDS, frozen,
                                           strata, TARGETS, weights)
from tools.erp_tiny.fit_pseudo_weight import matched


def toy():
    def box(label, w, score, *views):
        return dict(image_id=11, category_id=label, score=score, views=list(views),
                    bbox=[60., 80., w, w])
    return dict(images=[dict(id=11, width=1333, height=672)],
                annotations=[box(1, 8, .4, 'erp'), box(5, 8, .35, 'erp'),
                             box(5, 10, .35, 'z4', 'z6'), box(5, 20, .17, 'z4', 'z6'),
                             box(5, 32, .92, 'left'), box(5, 18, .34, 'band1'),
                             box(5, 12, .18, 'left', 'band1')])


class PseudoWeight(unittest.TestCase):
    def test_selection_geometry_and_no_category_identity(self):
        data = toy()
        idx, image, cat, size, x = examples(data)
        self.assertEqual(idx.tolist(), [0, 1, 2, 6])
        self.assertEqual(size.tolist(), [8, 8, 10, 12])
        self.assertEqual(cat.tolist(), [1, 5, 5, 5])
        self.assertTrue(np.all(image == 11))
        self.assertEqual(x[:, FIELDS.index('dual_zoom')].tolist(), [0, 0, 1, 0])
        data['annotations'][0]['category_id'] = 7
        np.testing.assert_array_equal(examples(data)[-1], x)
        data['annotations'][0]['views'] = ['not_a_training_view']
        with self.assertRaises(ValueError):
            examples(data)

    def test_class_scale_mass_and_shuffled_control(self):
        rng = np.random.default_rng(4)
        sizes = np.array([4., 7.9, 8., 12., 15., 16., 31., 8., 11., 20.])
        cat = np.array([5]*7+[10]*3)
        s = rng.uniform(.18, .95, len(sizes))
        residual = rng.normal(size=len(sizes))
        ref, placebo = (adjust(s, residual, cat, sizes, b) for b in (False, True))
        for out in [ref, placebo]:
            self.assertTrue(np.all(out >= .5*s))
            self.assertTrue(np.all(out <= np.minimum(2*s, 1.)))
            for group in strata(cat, sizes):
                self.assertAlmostEqual(out[group].sum(), s[group].sum(), 10)
            self.assertEqual(out[-1], s[-1])
        np.testing.assert_array_equal(placebo, adjust(s, residual, cat, sizes, True))
        self.assertFalse(np.allclose(ref, placebo))
        np.testing.assert_allclose(adjust(s, residual*0, cat, sizes), s, atol=1e-10)

    def test_only_eligible_novel_targets_change(self):
        data = toy()
        zero = np.zeros(len(FIELDS))
        coef = zero.copy()
        coef[FIELDS.index('dual_zoom')] = 2.
        table = dict(coef={TARGETS[1]:dict(views=coef.tolist(), score=zero.tolist())})
        new, stats = assign(data, table, 'views', [5])
        self.assertEqual(stats['candidates'], 3)
        self.assertGreater(new[2], new[1])
        self.assertAlmostEqual(new[1]+new[2]+new[6], .88)
        for i in [0, 3, 4, 5]:
            self.assertEqual(new[i], data['annotations'][i]['score'])
        self.assertEqual(data['annotations'][1]['score'], data['annotations'][2]['score'])
        table['coef'][TARGETS[1]]['views'][-1] = 1.
        with self.assertRaises(ValueError):
            estimate(examples(data)[-1], table['coef'], 'views')

    def test_training_label_ownership_respects_larger_candidates(self):
        data = toy()
        data['annotations'][0]['bbox'] = [60., 80., 31., 31.]
        data['annotations'][4]['category_id'] = 1
        gt = {11:[[1, 60., 80., 92., 112.]]}
        actual = matched(data, [0, 4], gt, [5])
        np.testing.assert_array_equal(actual, [[0., 0.], [1., 1.]])
        with self.assertRaises(ValueError):
            matched(data, [1], gt, [5])

    def test_frozen_coefficients_and_input_guard(self):
        for key in ['teacher', 'micro']:
            path, checksum = frozen(key)
            rec = json.loads(path.read_bytes())
            self.assertEqual(rec['fields'], list(FIELDS))
            self.assertEqual(len(rec['novel']), 18)
            self.assertEqual(len(rec['diagnostic']['folds']), 5)
            self.assertEqual(len(set(v for f in rec['diagnostic']['folds'] for v in f['excluded'])), 51)
            with self.assertRaises(ValueError):
                weights(path, path, 'size', rec['novel'], checksum)


@unittest.skipUnless(importlib.util.find_spec('mmdet'), 'requires ERP detector environment')
class WeightedRoIs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/erp_tiny'))
        import ovdet
        from mmdet.utils import register_all_modules
        register_all_modules()

    @classmethod
    def tearDownClass(cls):
        sys.path.pop(0)

    def test_branch_masks_and_repeated_indices(self):
        import torch
        from weighted_detector import update_targets
        gt = SimpleNamespace(revised_score=torch.tensor([.01, .36, .04]), human_count=1)
        for branch in ['cls', 'reg', 'both']:
            original = torch.tensor([.5, 1., .5, .5])
            s = SimpleNamespace(pos_assigned_gt_inds=torch.tensor([1, 0, 2, 1]),
                                pos_quality=original, pos_reg_quality=original.square())
            counts = update_targets(s, gt, branch)
            revised = torch.tensor([.6, 1., .2, .6])
            torch.testing.assert_close(s.pos_quality, original if branch == 'reg' else revised)
            torch.testing.assert_close(s.pos_reg_quality, original.square() if branch=='cls' else revised.square())
            self.assertEqual(counts.tolist(), [3, 3*int(branch!='reg'), 3*int(branch!='cls'), 0])

    def test_cyclic_crop_keeps_revised_score_attached(self):
        import torch
        from crop import project_teacher
        from ovdet.methods.baron.erp_regions import select_regions
        bank = SimpleNamespace(images={4:('t.jpg', 50, 100)},
            boxes={4:torch.tensor([[0.,21.,8.,31.],[40.,21.,50.,31.],[92.,21.,100.,31.]])},
            attributes={4:torch.tensor([[.23, 2, 4, 0], [.89, 2, 4, 0], [.41, 1, 4, 0]])})
        meta = dict(ori_shape=(50,100), img_id=4, img_path='p/t.jpg', erp_window=(85,10,30,26,True),
                    scale_factor=(1.,1.), img_shape=(26,30), flip=True, flip_direction='horizontal')
        args = (bank,meta,'cpu',torch.float32)
        original = project_teacher(*args)
        marked = project_teacher(*args, revised=torch.tensor([.38,.70,.12]))
        torch.testing.assert_close(marked.revised_score, torch.tensor([.38,.12]))
        def select(r):
            return select_regions(r, torch.empty(0,4), (26,30), single_min=.35,
                                  multi_min=.18, ignore_min=.15)
        a, old_guard = select(original)
        b, guard = select(marked)
        torch.testing.assert_close(a.bboxes, b.bboxes)
        torch.testing.assert_close(old_guard, guard)
        torch.testing.assert_close(b.scores, torch.tensor([.41, .23]))
        torch.testing.assert_close(b.revised_score, torch.tensor([.12, .38]))


if __name__ == '__main__':
    unittest.main()
