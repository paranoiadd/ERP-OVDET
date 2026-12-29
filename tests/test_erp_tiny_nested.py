from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np

from tools.erp_tiny.box_policy import adjust
from tools.erp_tiny.box_vote import COLUMNS as BOX
from tools.erp_tiny.fusion import merge
from tools.erp_tiny.nested import BUDGET, PROFILES, ROUTED, VIEWS, fuse, full, visible_features
from tools.erp_tiny.quality import COLUMNS, features, vote


class NestedViews(unittest.TestCase):
    def setUp(self):
        # A narrow central view covers the first object and misses the second.
        self.w, self.h = 2000, 1000
        self.raw = (
            np.array([[2,.71,10,480,40,512], [2,.64,300,100,330,130]],float),
            np.array([[2,.72,11,481,42,512], [2,.63,301,101,330,129]],float),
            np.array([[2,.69,10,480,41,511]],float))
        self.model = np.zeros((2,len(BOX)))
        self.model[:,0] = .5
        self.coef = np.zeros(len(COLUMNS))
        self.k = COLUMNS.index('visible')
        self.coef[self.k] = -.4
        self.band = PROFILES['combo_nested_thin_visible'].specs(self.w,self.h)[1]

    def test_cost_and_layout(self):
        for width,height in ((1920,960),(2000,1000),(3840,2048),(1280,720)):
            limit = full(width,height,'triple').padded_pixels
            for name,p in PROFILES.items():
                specs = p.specs(width,height)
                self.assertEqual(len(specs),1+int(p.has_middle(width,height)))
                self.assertTrue(all(s.roi.width==width and s.roi.x==0 for s in specs))
                if p.has_middle(width,height):
                    self.assertEqual(specs[0].width,2666)
                if p.shape in BUDGET and width==3840:
                    self.assertEqual(len(specs),1)
                    self.assertEqual(specs[0].width,5999)
                    self.assertLess(specs[0].padded_pixels/limit,1.02)
                    continue
                if p.shape in ROUTED:
                    self.assertEqual(specs[-1].width,5999 if width==3840 else 3999)
                    self.assertTrue(p.boxes and not p.scores and not p.middle)
                    continue
                self.assertEqual(specs[-1].width,3999)
                if p.shape != 'full':
                    self.assertLess(sum(s.padded_pixels for s in specs),limit)
                    self.assertAlmostEqual(specs[-1].roi.height/height,
                                           .25 if p.shape.endswith('thin') else 4/9,delta=.001)
                self.assertLessEqual(len(name),45)
        with self.assertRaises(ValueError):
            full(0,self.h,'double')

    def test_detector_script_imports_both_resolution_branches(self):
        # experiment.py puts tools/erp_tiny on sys.path and imports nested without a package.
        driver = Path(__file__).resolve().parents[1]/'tools'/'erp_tiny'
        program = """
import numpy as np
from box_vote import COLUMNS
from fusion import merge
from nested import PROFILES, fuse
model = np.zeros((2, len(COLUMNS)))
model[:, 0] = .5
a = np.array([[2, .71, 10, 480, 40, 512]])
b = np.array([[2, .69, 10, 480, 41, 511]])
for shape in ('thin', 'full'):
    policy = PROFILES['combo_nested_res'+shape+'_pair']
    high = fuse(policy, (a,b), 3840, 2048, model)
    np.testing.assert_array_equal(high, merge(a,b,3840,2048,'support'))
    low = fuse(policy, (a,b), 2000, 1000, model)
    if np.array_equal(low, merge(a,b,2000,1000,'support')):
        raise AssertionError('low-resolution correction was skipped')
"""
        subprocess.run([sys.executable, '-B', '-c', program], cwd=driver, check=True)

    def test_large_inputs_skip_out_of_range_correction(self):
        p = PROFILES['combo_nested_resthin_pair']
        raw = self.raw[::2]
        self.assertTrue(np.array_equal(fuse(p,raw,3840,2048,self.model),merge(*raw,3840,2048,'support')))
        low = PROFILES['combo_nested_thin_pair']
        np.testing.assert_array_equal(fuse(p,raw,self.w,self.h,self.model),
                                      fuse(low,raw,self.w,self.h,self.model))

    def test_per_image_budget_uses_only_observed_input_scales(self):
        from tools.erp_tiny.horizon import layout
        for key,p in PROFILES.items():
            if p.shape not in BUDGET:
                continue
            reference = PROFILES[key.replace('budget_','')]
            args = self.model, self.coef if p.scores else None
            self.assertEqual(p.specs(2000,1000),reference.specs(2000,1000))
            np.testing.assert_array_equal(fuse(p,self.raw,2000,1000,*args),
                                          fuse(reference,self.raw,2000,1000,*args))
            self.assertEqual(p.specs(3840,2048),(layout(3840,2048,'combo_band45'),))
            np.testing.assert_array_equal(fuse(p,self.raw[::2],3840,2048,*args),
                                          merge(*self.raw[::2],3840,2048,'support'))
            with self.assertRaises(ValueError):
                fuse(p,self.raw,3840,2048,*args)
            with self.assertRaises(ValueError):
                fuse(p,self.raw[::2],2000,1000,*args)

    def test_variable_archive_slots_are_checked_against_each_image(self):
        from tools.erp_tiny.nested_replay import split_views
        policy = PROFILES['combo_nested_budget_band_joint']
        shapes = {8:policy.specs(2000,1000),9:policy.specs(3840,2048)}
        rows = np.array([[8,0,2,.5,20,400,30,440],[8,1,2,.6,21,401,31,441],
                         [9,0,2,.8,60,1000,70,1040]],dtype=np.float32)
        middle,detail = split_views(rows,shapes,[2])
        self.assertEqual(set(middle),{8})
        self.assertEqual(set(detail),{8,9})
        np.testing.assert_array_equal(detail[9][0],rows[-1,2:])
        for index,value in [(0,10),(1,1),(5,5)]:
            wrong = rows.copy()
            wrong[-1,index] = value
            with self.assertRaises(ValueError):
                split_views(wrong,shapes,[2])

    def test_no_change_to_covered_opportunities(self):
        x = features(self.raw[0],self.raw,VIEWS,self.w,self.h)
        revised = visible_features(self.raw[0],self.raw,self.w,self.h,self.band)
        self.assertEqual(revised[0,self.k],x[0,self.k])
        self.assertAlmostEqual(revised[1,self.k],x[1,self.k]-1.)
        np.testing.assert_array_equal(np.delete(x,self.k,axis=1),np.delete(revised,self.k,axis=1))
        actual = visible_features(self.raw[0],self.raw,self.w,self.h,full(self.w,self.h,'triple'))
        np.testing.assert_array_equal(actual,x)

    def test_edge_partner_wins_over_geometry(self):
        # Top edge cuts the 2x object but not the visible, smaller partner at 3x.
        a = np.array([[5,.5,420,372,453,405]],float)
        b = np.array([[5,.7,420,377,453,405]],float)
        raw = (a,a.copy(),b)
        np.testing.assert_array_equal(visible_features(a,raw,self.w,self.h,self.band),
                                      features(a,raw,VIEWS,self.w,self.h))
        other = b.copy()
        other[0,0] = 3
        revised = visible_features(a,(a,a.copy(),other),self.w,self.h,self.band)
        self.assertEqual(revised[0,self.k],1.)

    def test_control_predictions_and_source_boxes(self):
        orig = [a.copy() for a in self.raw]
        w,h = self.w,self.h
        before = vote(self.raw,VIEWS,w,h)
        p = PROFILES['combo_nested_band_vote']
        np.testing.assert_array_equal(fuse(p,self.raw,w,h),before)
        p = PROFILES['combo_nested_band_joint']
        ref = adjust(before,self.raw,VIEWS,w,h,self.model,self.coef)
        np.testing.assert_array_equal(fuse(p,self.raw,w,h,self.model,self.coef),ref)
        p = PROFILES['combo_nested_thin_pair']
        raw = self.raw[::2]
        expected = adjust(merge(*raw,w,h,'support'),raw,('native','triple'),w,h,self.model)
        np.testing.assert_array_equal(fuse(p,raw,w,h,self.model),expected)
        for a,b in zip(self.raw,orig):
            np.testing.assert_array_equal(a,b)

    def test_only_unobservable_scores_change(self):
        def run(method):
            p = PROFILES['combo_nested_thin_'+method]
            result = fuse(p,self.raw,self.w,self.h,self.model,self.coef)
            return result[result[:,2].argsort()]
        old, new = run('joint'), run('visible')
        np.testing.assert_array_equal(old[0],new[0])
        np.testing.assert_array_equal(old[:,2:],new[:,2:])
        self.assertGreater(new[1,1],old[1,1])

    def test_table_contract_and_empty_inputs(self):
        for p in PROFILES.values():
            args = (self.model if p.boxes else None,self.coef if p.scores else None)
            raw = [np.empty((0,6))]*(2+int(p.middle))
            self.assertEqual(fuse(p,raw,self.w,self.h,*args).shape,(0,6))
            with self.assertRaises(ValueError):
                fuse(p,raw[:-1],self.w,self.h,*args)
            with self.assertRaises(ValueError):
                fuse(p,raw,self.w,self.h,args[0],None if p.scores else self.coef)


if __name__=='__main__':
    unittest.main()
