import unittest

import numpy as np

from tools.erp_tiny.clip_cache import key
from tools.erp_tiny.clip_patch import GRID, patch, sampling
from tools.erp_tiny.clip_rank import margin, match_rows, permutation, update
from tools.erp_tiny.clip_text import tokens


class ClipPatch(unittest.TestCase):
    def test_narrow_frames_are_planar_and_do_not_wrap(self):
        rgb = np.zeros((80,140,3),np.uint8)
        rgb[:,120:,1] = 255
        box = [0,20,20,20]
        p = patch(rgb,box,'tangent')
        np.testing.assert_array_equal(p,patch(rgb,box,'flat'))
        self.assertLess(np.abs(p[:,112,0]).max(),.02)
        full = np.zeros((80,160,3),np.uint8)
        full[:,-16:,1] = 255
        self.assertGreater(patch(full,box,'flat')[1,112,0],1.)
        self.assertEqual(key('a',140,80,box,'tangent'),key('a',140,80,box,'flat'))
        self.assertNotEqual(key('a',160,80,box,'tangent'),key('a',160,80,box,'flat'))

    def test_orthogonal_tangent_axes_and_center(self):
        # A square physical patch covers twice as many ERP x-pixels at sixty degrees.
        u,v,cyclic,mask = sampling(1200,600,[595,95,10,10],'tangent')
        self.assertTrue(cyclic)
        self.assertIsNone(mask)
        self.assertAlmostEqual(float(u[111:113,111:113].mean()),599.5,places=3)
        self.assertAlmostEqual(float(v[111:113,111:113].mean()),99.5,places=3)
        dx = u[112,120]-u[112,104]
        dy = v[120,112]-v[104,112]
        self.assertAlmostEqual(float(dx/dy),2.,delta=.02)
        self.assertEqual(len(GRID),224)

    def test_pole_does_not_leak_opposite_vertical_edge(self):
        rgb = np.zeros((60,120,3),np.uint8)
        rgb[-4:,:,2] = 255
        crop = patch(rgb,[35,0,8,8],'flat')
        self.assertLessEqual(float(crop[2].max()),.01)
        self.assertTrue(np.all(crop[:,0,0]==0.))

    def test_mask_preserves_all_visible_context(self):
        rgb = np.random.default_rng(67).integers(0,256,(128,256,3),dtype=np.uint8)
        box = [100,28,20,14]
        view = patch(rgb,box,'tangent')
        erased = patch(rgb,box,'erased')
        mask = sampling(256,128,box,'erased')[-1]
        self.assertTrue(mask[112,112] and not mask[0,0])
        np.testing.assert_array_equal(view[:,~mask],erased[:,~mask])
        self.assertTrue((erased[:,mask]==0).all())
        with self.assertRaises(ValueError):
            patch(rgb,[-1,0,1,8],'flat')


class ClipRanking(unittest.TestCase):
    def test_bpe_and_full_vocabulary(self):
        self.assertEqual(tokens('a photo of a dog.'),(49406,320,1125,539,320,1929,269,49407))
        with self.assertRaises(ValueError):
            tokens('unverified+template')
        labels = np.array([1,71])
        text = np.eye(71,512)
        scores = margin(text[[0,0]],text,labels)
        self.assertAlmostEqual(scores[0],np.log(71.))
        self.assertAlmostEqual(scores[0]-scores[1],100.)
        with self.assertRaises(ValueError):
            margin(text[[0,0]],text,labels-1)

    def test_no_cross_class_or_scale_shuffle(self):
        labels = np.repeat([3,5],8)
        short = np.tile([5,7,8,12,18,27,50,60],2)
        perm = permutation(labels,short)
        self.assertTrue((perm!=np.arange(len(perm))).all())
        np.testing.assert_array_equal(labels[perm],labels)
        np.testing.assert_array_equal(np.floor(np.log2(short[perm])),np.floor(np.log2(short)))

    def test_score_bounds_and_zero_evidence(self):
        p = np.array([.5,.5,0.,1.])
        labels = np.full(4,10)
        size = np.array([8.,48.,16.,9.])
        signals = dict(tangent=np.array([-33.,80.,1.,-1.]),erased=np.array([-33.,80.,1.,-1.]))
        np.testing.assert_allclose(update(p,labels,size,signals,'tangent'),[1/3,2/3,0.,1.])
        np.testing.assert_allclose(update(p,labels,size,signals,'small'),[1/3,.5,0.,1.])
        np.testing.assert_array_equal(update(p,labels,size,signals,'difference'),p)
        self.assertEqual(signals['tangent'][0],-33.)

    def test_one_to_one_box_identity(self):
        row = dict(image_id=1,category_id=2,bbox=[1,2,3,4])
        tags,idx = match_rows([row],dict(source=[dict(row,score=.4)]))
        self.assertEqual((tags[0],idx[0]),('source',0))
        for other in (dict(row,image_id=10),dict(row,category_id=3),dict(row,bbox=[1.000001,2,3,4])):
            with self.assertRaises(ValueError):
                match_rows([row],dict(source=[other]))
