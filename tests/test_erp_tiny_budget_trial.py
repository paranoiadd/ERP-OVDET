import unittest
import numpy as np

from tools.erp_tiny.budget_trial import PRIMARY, alternatives, cost, mix, summarize
from tools.erp_tiny.source_view_replay import CONTROLS, budgets


class BudgetTrial(unittest.TestCase):
    def setUp(self):
        self.groups = [('v',1)]*3+[('v',2)]*2+[('v',3)]*2+[('b',4)]*3
        self.active = np.arange(10)<5

    def test_full_view_packing_only_clips_coordinates_outside_the_image(self):
        from tools.erp_tiny.nested_replay import pack_full
        images = [dict(id=9,width=2000,height=1000)]
        rows = {9:np.array([[17.,.5,1930.,700.,2000.0001220703125,730.]])}
        out,n = pack_full(rows,images,'double')
        self.assertEqual(n,1)
        self.assertEqual(out[9][0,4],2000.)
        self.assertGreater(rows[9][0,4],2000.)
        rows[9][0,4] = 2000.5
        with self.assertRaises(ValueError):
            pack_full(rows,images,'double')

    def test_match_the_rounding_of_full_height_strips(self):
        from tools.erp_tiny.horizon import layout
        from tools.erp_tiny.nested import full, PROFILES
        for w,h in ((1920,960),(2000,1000)):
            actual = layout(w,h,'combo_source_full')
            self.assertEqual(actual.height,1999)
            self.assertEqual(full(w,h,'triple').height,2000)
            for name in ('combo_source_full','combo_nested_resfull_pair'):
                self.assertEqual(CONTROLS[name][0],'combo_full30')
                self.assertEqual(layout(w,h,CONTROLS[name][0]),actual)
            self.assertEqual(PROFILES['combo_nested_resfull_pair'].specs(w,h),(actual,))

    def test_assignments(self):
        flags, slices = alternatives(self.active,self.groups,30)
        self.assertEqual(flags.shape,(65,10))
        self.assertTrue(np.array_equal(flags,alternatives(self.active,self.groups,30)[0]))
        self.assertEqual(list(flags[:5].sum(1)),[0,10,5,3,2])
        self.assertTrue((flags[5:].sum(1)==5).all())
        self.assertFalse(flags[slices['within_source'],7:].any())
        self.assertTrue(flags[slices['global_frames'],7:].any())
        self.assertFalse((flags[3]&flags[4]).any())
        with self.assertRaisesRegex(ValueError,'complete'):
            alternatives(np.arange(10)<4,self.groups,3)

    def test_negative_scene_counts_only_real_novel_categories(self):
        from tools.erp_tiny.source_view_replay import split_rows
        class Truth:
            cats = {1:dict(name='known'),2:dict(name='new')}
            anns = {8:dict(category_id=2,image_id=3),9:dict(category_id=2,image_id=3)}
        records = [dict(image_id=5,category_id=c,score=s) for c,s in ((1,.7),(2,.5),(2,.499))]
        row, = split_rows(Truth,[8,9],[0],[True,True],records,{5})
        self.assertEqual(row,dict(images=1,novel_labeled_images=0,category='new',
                                  gt=0,small_gt=0,small_hits=0,detections_all_sizes_score_ge_half=1))
        row, = split_rows(Truth,[8,9],[0],[True,True],records,{3})
        self.assertEqual((row['gt'],row['small_gt'],row['small_hits']),(2,1,1))
        self.assertEqual(row['detections_all_sizes_score_ge_half'],0)

    def test_pixel_cost_includes_different_number_of_views(self):
        ims = [dict(width=3840,height=2048)]*5+[dict(width=1920,height=960)]*5
        flags, _ = alternatives(self.active,self.groups,10)
        result = cost(ims,CONTROLS[PRIMARY],flags)
        class Fake:
            imgs = dict(enumerate(ims))
        px,_,n = budgets(Fake,PRIMARY)
        self.assertEqual(result['detail_pixels'][2],px)
        self.assertEqual(n,25)
        self.assertEqual(list(result['forwards'][:5]),[30,20,n,27,28])
        self.assertTrue((result['forwards'][5:]==n).all())

    def test_full_switch_replaces_instead_of_adding(self):
        flags, slices = alternatives(self.active,self.groups,30)
        result = mix(flags,np.ones(10),np.arange(10))
        self.assertEqual(list(result[:5]),[10,45,15,10,15])
        s = summarize(result,slices['global_frames'])
        self.assertAlmostEqual(s['excess'],15-s['random_mean'])
        self.assertEqual(s['draws'],30)
        with self.assertRaises(ValueError):
            mix(flags,np.arange(9),np.arange(10))


if __name__=='__main__':
    unittest.main()
