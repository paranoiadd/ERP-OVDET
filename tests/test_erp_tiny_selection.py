from pathlib import Path
import json
import unittest

import numpy as np

from tools.erp_tiny.prepare import DEFAULT, select
from tools.erp_tiny.sector_prior import SectorPrior
from tools.erp_tiny.student_prior import SELECTION, PRIOR, parent_key, reconsider


class DetectorSelection(unittest.TestCase):
    def test_new_profiles_keep_the_original_references(self):
        recipe = json.loads((DEFAULT.parent/'selection_views.json').read_bytes())
        self.assertTrue(set(SELECTION).isdisjoint(PRIOR))
        plan = select(recipe)
        jobs = [j for j in plan if j['profile'] in SELECTION]
        self.assertEqual(len(jobs),10)
        for j in jobs:
            self.assertLessEqual(len(j['profile']),45)
            base = parent_key(j,plan)
            chain = select(recipe,[j['id']])
            self.assertEqual(len([c for c in chain if c['id']==base]),1)
            self.assertEqual(chain[-1],j)

    def test_original_base_survives_and_extra_novel_can_win(self):
        model = SectorPrior('sector',np.array([1,2]),np.array([3]),np.zeros((2,2)),np.array([-9.,9.]))
        native = np.array([[3,.9,20*i,870,20*i+12,890] for i in range(99)]
                          +[[1,.20,2000,870,2012,890]])
        extra = np.array([[2,.19,2020,870,2032,890]])
        raw = [native,extra]
        key = 'combo_nested_prior_budget_protected'
        expected = reconsider(key,model,raw,4096,2048,object(),object(),zero_based=False)
        self.assertEqual(len(expected),100)
        np.testing.assert_array_equal(expected[:99],native[:99].astype(np.float32))
        self.assertEqual(expected[99,0],2)
        zero = [x.copy() for x in raw]
        for x in zero:
            x[:,0] -= 1
        detector = reconsider(key,model,zero,4096,2048,object(),object(),zero_based=True)
        detector[:,0] += 1
        np.testing.assert_array_equal(detector,expected)
        self.assertEqual(native[-1,0],1)
        self.assertEqual(zero[0][-1,0],0)
        with self.assertRaises(ValueError):
            reconsider(key,model,raw,1920,960,object(),object(),zero_based=False)
        with self.assertRaises(ValueError):
            reconsider('combo_nested_prior_budget_sector',model,raw,4096,2048,object(),object(),zero_based=False)
