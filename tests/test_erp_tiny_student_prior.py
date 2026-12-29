import unittest
import numpy as np

from tools.erp_tiny.sector_prior import SectorPrior
from tools.erp_tiny.student_prior import PRIOR, PROFILES, CORE, adjust, check_common, parent_key


class OnlinePrior(unittest.TestCase):
    def test_zero_based_and_serialized_scores(self):
        model = SectorPrior('sector', np.array([1]), np.array([2,3]),
                            np.ones((4,1)), np.zeros(1))
        rows = np.array([[1.,.234567891,2.,2.,8.,10.],[2.,.86753098,2.,3.,12.,11.]])
        before = rows.copy()
        off = adjust(model,rows,rows,200,100,zero_based=False)
        live = rows.copy()
        live[:,0] -= 1
        out = adjust(model,live,live,200,100,zero_based=True)
        out[:,0] += 1
        np.testing.assert_equal(off,out)
        np.testing.assert_equal(rows,before)
        self.assertGreater(off[0,1],rows[0,1])
        self.assertEqual(out[1,1],np.float32(rows[1,1]))
        np.testing.assert_equal(out[:,2:],rows[:,2:])
        self.assertEqual(adjust(model,live[:0],live[:0],200,100,zero_based=True).shape,(0,6))

    def test_prior_never_adds_a_view(self):
        self.assertTrue(PRIOR)
        for key, method in PRIOR.items():
            self.assertLessEqual(len(key),45)
            self.assertNotIn(key,CORE)
            self.assertIs(PROFILES[key],CORE[method.parent])
            for w,h in [(1920,960),(3840,2048)]:
                self.assertEqual(CORE[method.parent].specs(w,h),PROFILES[key].specs(w,h))

    def test_unique_parent_and_final_export(self):
        from tools.erp_tiny.prior_verify import exported
        job=dict(id='raw',profile='combo_nested_budget_band_joint',config='world_full',
                 seed=3407,source='last',action='infer')
        prior=dict(job,id='sector',profile='combo_nested_prior_budget_sector')
        self.assertEqual(parent_key(prior,[job,prior]),'raw')
        for bad in ([prior], [dict(job,seed=11)], [job,dict(job,id='second')], [dict(job,action='train')]):
            with self.assertRaises(ValueError):
                parent_key(prior,bad)
        rows=[dict(image_id=1,category_id=2,score=.1987654321,bbox=[1.,1.,2.1,3.3])]
        out=exported(rows)
        self.assertEqual(out[0]['score'],float(np.float32(rows[0]['score'])))
        self.assertEqual(out[0]['bbox'],rows[0]['bbox'])
        self.assertNotEqual(out[0]['score'],rows[0]['score'])

    def test_forbid_reusing_another_seed_or_table(self):
        job = dict(id='unadjusted',source='last',seed=3407,action='infer',config='world_full',
                   profile='combo_nested_budget_band_joint')
        original = dict(job=job,input_sha256='a',windows=100,box_sha256='b',calibration_sha256='c')
        deployed = dict(original,job=dict(job,id='live',profile='combo_nested_prior_budget_sector'))
        check_common(original,deployed,'unadjusted')
        for key in ('calibration_sha256','box_sha256','windows','input_sha256'):
            with self.assertRaises(ValueError):
                check_common(original,dict(deployed,**{key:'other'}),'unadjusted')
        with self.assertRaises(ValueError):
            check_common(original,dict(deployed,job=dict(deployed['job'],seed=3409)),'unadjusted')


if __name__=='__main__':
    unittest.main()
