import unittest
import numpy as np

from tools.erp_tiny.series import effect


class MatchedSeeds(unittest.TestCase):
    @staticmethod
    def pair(values):
        return dict(AP=values[0]), dict(AP=np.array(values, dtype=float))

    def test_common_seed_and_shared_draws(self):
        records = {'a':{7:self.pair([3,3,2]),8:self.pair([5,4,6]),9:self.pair([100,100,100])},
                   'b':{7:self.pair([2,1,2]),8:self.pair([2,2,2])}}
        result = effect(records,{'a':1,'b':-1},1)
        self.assertEqual(result['matched_seeds'],[7,8])
        self.assertEqual(result['effect']['AP']['per_seed'],[1.,3.])
        self.assertAlmostEqual(result['effect']['AP']['sd'], 2**.5)
        # The seed-wise uncertainty is large but cancels in both shared scene draws.
        np.testing.assert_allclose(result['scene_intervals']['AP'],[2.,2.])

    def test_missing_seed_has_no_effect(self):
        data = dict(a={7:self.pair([1,2])}, b={8:self.pair([3,4])})
        self.assertIsNone(effect(data,dict(a=1,b=-1),1))


if __name__=='__main__':
    unittest.main()
