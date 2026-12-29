import unittest
import numpy as np

from tools.erp_tiny.ring_style import rings, design
from tools.erp_tiny.ring_gate import RingGate
from tools.erp_tiny.scene_style import descriptor


class TestRingStyle(unittest.TestCase):
    def test_horizontal_periodicity_and_pole_symmetry(self):
        rng = np.random.default_rng(3407)
        img = rng.integers(0,256,(96,192,3),dtype=np.uint8)
        x = rings(img)
        self.assertEqual(x.shape,(12,13))
        np.testing.assert_allclose(x,rings(np.roll(img,31,axis=1)),rtol=0,atol=1.e-12)
        np.testing.assert_allclose(x,np.roll(rings(img[::-1]),6,axis=0),rtol=0,atol=1.e-12)
        for name,dims in [('bands',102),('relative',228),('rings',156),('equator',154),('combined',258)]:
            values = design(descriptor(img)[None],x[None],name)
            self.assertEqual(values.shape,(1,dims))
            self.assertTrue(np.isfinite(values).all())

    def test_array_trees(self):
        nodes = np.zeros((4,3,5))
        nodes[2,0] = [1,2,0,.5,0]
        nodes[2,1,4] = np.log(3.)
        nodes[2,2,4] = -np.log(3.)
        gate = RingGate(dict(nodes=nodes,mode='combined',base=[0.,0.,0.,0.]))
        a = np.zeros((8,16,3),np.uint8)
        b = np.full_like(a,255)
        p = gate.predict(np.stack([descriptor(a),descriptor(b)]),np.stack([rings(a),rings(b)]))
        np.testing.assert_allclose(p[:,2],[.5,.1])
        np.testing.assert_allclose(p[0],gate.image(a))
        np.testing.assert_allclose(p.sum(1),[1.,1.])

    def test_bad_shapes_and_cyclic_tree(self):
        with self.assertRaises(ValueError):
            rings(np.ones((4,8,3),np.uint8))
        nodes = np.ones((4,2,5))
        gate = RingGate(dict(nodes=nodes,mode='combined',base=[0.]*4))
        with self.assertRaises(ValueError):
            gate.image(np.zeros((64,128,3),np.uint8))
        with self.assertRaises(ValueError):
            design(np.zeros((1,6,17)),np.zeros((1,11,13)),'rings')


if __name__=='__main__':
    unittest.main()
