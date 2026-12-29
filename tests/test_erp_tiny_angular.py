import unittest
import numpy as np

from tools.erp_tiny.angular import Angular, contrasts, neighborhoods, samples, separation, shrink


class AngularContext(unittest.TestCase):
    def test_poles_and_seam(self):
        a, b = np.radians([[-179., 80.], [179., 80.]])
        self.assertGreater(np.degrees(separation(a,b,'plane')),350)
        self.assertAlmostEqual(np.degrees(separation(a,b,'wrap')),2)
        self.assertLess(np.degrees(separation(a,b,'sphere')),.36)

    def test_periodic_spacing_and_classwise_nearest_vote(self):
        points = np.radians([[179.,0.], [0.,0.], [-179.,0.]])
        labels = np.array([1,2,2])
        keys, bins = neighborhoods(points[:1],points[1:],labels[1:],'sphere')
        self.assertEqual(keys.tolist(), [2])
        self.assertEqual(bins.tolist(), [[0]])
        keys, a, b = contrasts(points, labels, np.ones(3,bool),'sphere',0)
        self.assertEqual(keys.tolist(),[1,2])
        # Each target category contributes a total count of one, regardless of frequency.
        np.testing.assert_allclose(a.sum((0,2)), [1,1])
        np.testing.assert_allclose(b.sum((0,2)), [1,1])
        np.testing.assert_allclose(a[:,0,:].sum(1),[0.,.5,.5])
        rotated = points.copy()
        rotated[:,0] = (rotated[:,0]+.25+np.pi)%(2*np.pi)-np.pi
        _, c, d = contrasts(rotated, labels, np.ones(3,bool),'sphere',0)
        np.testing.assert_array_equal(a, c)
        # Uniform spans can fall exactly on quantization boundaries. The per-class mass is invariant.
        np.testing.assert_allclose(b.sum(2), d.sum(2))

    def test_uninformative_or_mismatched_reference(self):
        data = np.array([[1.,3.,1.,0.],[0.,0.,0.,0.]])
        np.testing.assert_allclose(shrink(data,data),0.,atol=1e-12)
        with self.assertRaises(ValueError):
            shrink(data, data+1)

    def test_no_novel_training_labels_and_no_perspective_input(self):
        train = dict(images=[dict(id=1,width=2000,height=1000)],categories=[],
                     annotations=[dict(category_id=2,image_id=1,bbox=[0,0,80,80])])
        teacher = dict(train,annotations=[])
        with self.assertRaises(ValueError):
            list(samples(train,teacher,{2}))
        self.assertEqual(len(list(samples(train,teacher,{1}))),1)
        train['images'][0]['width'] = 1930
        self.assertEqual(list(samples(train,teacher,{1})),[])

    def test_one_based_ids_empty_inputs_and_same_class_exclusion(self):
        lift = np.ones((4,4,4))
        model = Angular('sphere',lift,np.ones(4,bool))
        x = np.array([[1.,.4,0.,0.,12.,12.]])
        y = np.array([[2.,.8,0.,0.,80.,80.]])
        self.assertGreater(model.rerank(x,y,2000,1000)[0,1],x[0,1])
        np.testing.assert_array_equal(model.rerank(x,y,2000,1050),x)
        np.testing.assert_array_equal(model.rerank(x,y[:0],2000,1000),x)
        y[0,0]=1
        np.testing.assert_array_equal(model.rerank(x,y,2000,1000),x)
        y[0,0]=0
        with self.assertRaises(ValueError):
            model.rerank(x,y,2000,1000)
