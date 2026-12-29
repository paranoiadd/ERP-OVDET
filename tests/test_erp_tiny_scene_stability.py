"""Keep the scene and category units separate when estimating a fixed model's performance."""
import unittest
import numpy as np

from tools.erp_tiny.scene_stability import held_out, recipes, summarize


class TestSceneStability(unittest.TestCase):
    def test_hold_out_whole_source_in_original_order(self):
        tags,w = held_out(['b','a','b','c'])
        self.assertEqual(tags,['full','exclude_a','exclude_b','exclude_c'])
        np.testing.assert_array_equal(w,[[1,1,1,1],[1,0,1,1],[0,1,0,1],[1,1,1,0]])
        self.assertEqual(sum(map(len,recipes().values())),16)

    def test_excludes_deterministic_rows_from_interval(self):
        a = np.array([[100.,3.,4.,2.,6.],[80.,1.,8.,np.nan,8.]])
        summary,controls = summarize([a,a+2],2)
        np.testing.assert_allclose(controls,[91.,3.])
        self.assertEqual(summary['draws'],3)
        self.assertEqual(summary['complete'],2)
        np.testing.assert_allclose([summary['low'],summary['high']],np.percentile([7.,3.,8.],[2.5,97.5]))
        np.testing.assert_allclose([summary['complete_low'],summary['complete_high']],
                                   np.percentile([7.,8.],[2.5,97.5]))

    def test_different_class_support_rejected(self):
        a = np.array([[1.,2.,3.],[0.,5.,6.]])
        b = a.copy()
        b[1,1] = np.nan
        with self.assertRaises(ValueError):
            summarize([a,b],1)


if __name__=='__main__':
    unittest.main()
