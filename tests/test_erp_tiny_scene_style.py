import unittest

import numpy as np

from tools.erp_tiny.scene_style import descriptor, features, normalize
from tools.erp_tiny.fit_scene_style import classify, fit


class PanoramaAppearance(unittest.TestCase):
    def test_yaw_invariance_and_latitude_information(self):
        rng = np.random.default_rng(3407)
        image = rng.integers(0,256,size=(192,384,3),dtype=np.uint8)
        values = descriptor(image)
        self.assertEqual(values.shape,(6,17))
        np.testing.assert_allclose(values,descriptor(np.roll(image,72,axis=1)),atol=1.e-13)
        image[:32,:,:] = 0
        image[-32:,:,:] = 255
        values = descriptor(image)
        self.assertEqual(values[0,11],1.)
        self.assertEqual(values[5,12],1.)
        self.assertEqual(values[5,7],0.)

    def test_isolated_feature_groups_and_shapes(self):
        bands = np.ones((2,6,17))
        cues = np.zeros((2,50))
        for k,d in [('global',17),('bands',102),('joint',152)]:
            x = features(bands,cues,k)
            self.assertEqual(x.shape,(2,d))
            y = features(bands,cues+1,k)
            np.testing.assert_equal(np.any(y!=x),k=='joint')
        with self.assertRaises(ValueError):
            features(bands,np.zeros((1,50)),'joint')
        with self.assertRaises(ValueError):
            descriptor(np.zeros((100,200),np.uint8))

    def test_frozen_training_scalers(self):
        x = np.repeat(np.eye(4),12,axis=0)
        y = np.repeat(np.arange(4),12)
        params = fit(x,y)
        np.testing.assert_array_equal(classify(x,params).argmax(1),y)
        np.testing.assert_allclose(classify(x,params)[:1],classify(x[:1],params))
        empty = normalize(np.ones((12,3)))[0]
        np.testing.assert_array_equal(empty,np.zeros_like(empty))
