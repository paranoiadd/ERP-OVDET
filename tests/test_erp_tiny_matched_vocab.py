import unittest
from types import SimpleNamespace
import numpy as np

from tools.erp_tiny.matched_vocab import assign, evidence, geometry


class VocabularyPairs(unittest.TestCase):
    def test_gap_change_is_a_within_pair_contrast(self):
        from tools.erp_tiny.matched_vocab import differences
        ids = np.array([0,0,1])
        matrices = np.array([[1,1],[0,2],[2,0],[1,1]])
        counts = matrices @ np.array([2,1])
        left = dict(hit=np.array([True,True,False]))
        right = dict(hit=np.array([True,True,True]))
        origin = dict(hit=np.array([False,False,False]))
        group = {'all':np.ones(3,bool)}
        row, = differences('after','before',(origin,origin),(left,right),
                           group,ids,{'all':counts},matrices,1)
        self.assertAlmostEqual(row['base_delta_pp'],200/3)
        self.assertAlmostEqual(row['novel_delta_pp'],100)
        self.assertAlmostEqual(row['gap_delta_pp'],100/3)
        self.assertEqual(row['draws'],3)
        self.assertGreater(row['gap_high'],95)
        self.assertLess(row['gap_low'],5)

    def test_assignment_maximizes_cardinality(self):
        # Only the first Base instance has a feasible match with candidate two.
        b = np.array([[12.,15.,.5],[12.,15.,.41]])
        n = np.array([[12.,15.,.5],[12.,15.,.58]])
        self.assertEqual(assign(b,n).tolist(), [[0,1],[1,0]])
        self.assertEqual(assign(b,n[:0]).shape, (0,2))

    def test_no_cross_bin_or_distant_matches(self):
        b = np.array([[15.,15.,.5]])
        for size in ((16.,16.,.5),(15.,30.,.5),(15.,15.,.62),(11.,12.,.5)):
            self.assertEqual(len(assign(b, np.array([size]))), 0)
        self.assertEqual(assign(b, np.array([[12.,15.,.6]])).tolist(), [[0,0]])

    def test_integer_raster_and_latitude(self):
        result = geometry([dict(bbox=[0,240,20,20])],2000,1000)
        np.testing.assert_allclose(result, [[13.33,13.34,.25]])

    def test_localized_wrong_class_and_duplicate_do_not_count_as_hits(self):
        gt = SimpleNamespace(anns={i:dict(image_id=1,category_id=k,bbox=[x,0,10,10])
                                   for i,k,x in [(10,9,0),(11,9,0),(12,8,0),(13,8,40)]})
        det = {1: np.array([[9,.8,0,0,10,10]])}
        prop = {1: np.array([[40,0,50,10,.7]])}
        e = evidence(gt,[10,11,12,13],det,{10},prop)
        for key,n in [('match50',0),('same_label_unmatched',1),('wrong_labels_only',2),
                      ('no_overlap',3),('rpn1000',3)]:
            self.assertEqual(np.where(e[key])[0].tolist(), [n])
