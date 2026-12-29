import contextlib
import io
import unittest

import numpy as np
from pycocotools.coco import COCO

from tools.erp_tiny.audit import evaluate
from tools.erp_tiny.paired import calculate
from tools.erp_tiny.route_test import matched, randomize, virtual_dataset, weights


class RouteTest(unittest.TestCase):
    def test_same_forward_budget_per_resolution(self):
        groups = [1, 1, 2, 2, 2, 3, 3]
        active = np.array([True, False, True, False, False, True, False])
        available = np.array([True, True, True, True, False, True, False])
        trials = randomize(active, available, groups, 200, 3407)
        self.assertFalse(trials[:, 4].any())
        self.assertFalse(trials[:, 6].any())
        for g in (1, 2, 3):
            np.testing.assert_array_equal(trials[:, np.array(groups)==g].sum(1), 1)
        self.assertGreater(np.unique(trials, axis=0).shape[0], 1)
        np.testing.assert_array_equal(trials, randomize(active, available, groups, 200, 3407))

    def test_each_mixed_schedule_matches_full_coco_recomputation_including_ties(self):
        gt = COCO()
        ids = (8, 19, 44)
        gt.dataset = dict(info={}, categories=[dict(id=1,name='object')],
                          images=[dict(id=k,height=80,width=160) for k in ids],
                          annotations=[dict(id=k,image_id=k,category_id=1,iscrowd=0,
                                            bbox=[10,10,10,10],area=100) for k in ids])
        with contextlib.redirect_stdout(io.StringIO()):
            gt.createIndex()
        def pred(i, x):
            return dict(image_id=i, category_id=1, bbox=[x,10,10,10], score=.5)
        low = [pred(8,0),pred(8,10),pred(19,10),pred(44,4)]
        high = [pred(8,10),pred(19,0),pred(44,11)]
        options = np.array([[1,0,1],[0,0,0],[0,1,0],[1,1,1]], dtype=bool)
        matrix = weights(options)
        np.testing.assert_array_equal(matrix[1:].reshape(-1,3,2).sum(2),1)
        alt, detections = virtual_dataset(gt, low, high)
        summary = calculate(alt, detections, matrix)
        for n, option in enumerate(options):
            out = [dict(r) for k,flag in zip(ids,option)
                   for r in (high if flag else low) if r['image_id']==k]
            matched(low, high, out, dict(zip(ids,option)))
            expected, _, _ = evaluate(gt,out)
            for name, v in summary.items():
                self.assertAlmostEqual(v[:,n+1].mean(), expected[name], places=7)

    def test_fail_on_different_boxes(self):
        a = dict(image_id=1,category_id=1,score=.5,bbox=[0,0,3,3])
        b = dict(a,score=.4)
        with self.assertRaises(ValueError):
            matched([a],[b],[a],{1:True})
        with self.assertRaises(ValueError):
            matched([a],[b],[],{1:False})
