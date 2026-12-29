import unittest

import numpy as np
from tools.erp_tiny.fusion import merge
from tools.erp_tiny.horizon import layout
from tools.erp_tiny.strip_pair import PROFILES, discount, fuse_strips, opportunity


class TwoStrips(unittest.TestCase):
    def setUp(self):
        self.empty = np.empty((0,6))
        self.a = np.array([[5,.8,100,460,136,500]],float)
        self.b = np.array([[5,.6,101,461,137,501]],float)
        self.low = (2000,1000)
        self.high = (3840,2048)

    def fused(self,mode,x,y):
        return fuse_strips(PROFILES['combo_twostrip_fixed_'+mode],(self.empty,x,y),*self.low)

    def test_visibility_near_crop_edges_and_at_small_span(self):
        strip = layout(*self.low,'combo_thin30')
        rows = np.array([[5,.8,100,300,136,340], [5,.8,100,375,136,423],
                         [5,.8,100,460,103,464], [5,.8,100,460,136,500]],float)
        np.testing.assert_array_equal(opportunity(rows,strip),[0.,0.,0.,1.])
        aware,blind = rows.copy(),rows.copy()
        discount(aware,self.empty,strip,'joint')
        discount(blind,self.empty,strip,'blind')
        np.testing.assert_allclose(aware[:,1],[.8,.8,.8,.4])
        np.testing.assert_allclose(blind[:,1],.4)

    def test_match_and_vote_do_not_modify_input(self):
        inputs = self.a.copy(), self.b.copy()
        union = self.fused('union',*inputs)
        expected = merge(self.empty,np.concatenate(inputs),*self.low,'support')
        np.testing.assert_array_equal(union,expected)
        scores = self.fused('vote',*inputs)
        self.assertEqual(scores.shape,(1,6))
        self.assertAlmostEqual(scores[0,1],.8+.35*.2*.6)
        np.testing.assert_array_equal(scores[0,2:],self.a[0,2:])
        corrected = self.fused('box',*inputs)
        np.testing.assert_allclose(corrected[0,2:],self.a[0,2:]+.6/1.4)
        np.testing.assert_allclose(self.fused('joint',*inputs),corrected)
        np.testing.assert_array_equal(inputs[0],self.a)
        np.testing.assert_array_equal(inputs[1],self.b)

    def test_different_labels_are_never_merged(self):
        conflict = self.b.copy()
        conflict[:,0]=6
        first = self.fused('joint',self.a,conflict)
        result = self.fused('rival',self.a,conflict)
        self.assertEqual(result.shape,(2,6))
        self.assertTrue(np.all(result[:,1]<first[:,1]))
        np.testing.assert_array_equal(result[:,2:],first[:,2:])
        self.assertAlmostEqual(result[0,1],.4*(1.-.5*.6))

    def test_crowds_and_truncation_floor(self):
        strip = layout(*self.low,'combo_band30')
        rows = self.a.copy()
        others = np.tile(self.b,(100,1))
        others[:,0] = 6
        discount(rows,others,strip,'miss')
        self.assertAlmostEqual(rows[0,1],.7)
        rows = np.vstack((self.a,self.b))
        original = rows.copy()
        discount(rows,self.b,strip,'joint')
        np.testing.assert_array_equal(rows,original)
        many = np.tile(self.b,(120,1))
        many[:,0] = np.arange(120)
        self.assertEqual(len(self.fused('joint',many,self.empty)),100)

    def test_geometry_and_serialization_modes(self):
        for key,policy in PROFILES.items():
            with self.subTest(profile=key):
                low,high = policy.specs(*self.low),policy.specs(*self.high)
                self.assertEqual([s.width for s in low],[3999,3999])
                self.assertEqual(high[0].width,3999)
                self.assertEqual(high[1].width,5999 if '_routed_' in key else 3999)
                self.assertEqual(fuse_strips(policy,(self.empty,)*3,*self.low).shape,(0,6))
                with self.assertRaises(ValueError):
                    fuse_strips(policy,(self.empty,)*2,*self.low)
