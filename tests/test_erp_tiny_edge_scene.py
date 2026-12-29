import unittest
import numpy as np

from tools.erp_tiny.edge_scene import DOMAINS, adjust, classification, context
from tools.erp_tiny.edge_regression import SELF
from tools.erp_tiny.fit_edge_scene import classifier


class SceneExpert(unittest.TestCase):
    def test_base_only_and_independent_of_coordinates(self):
        rows = np.array([[11,.7,0,0,40,20],[11,.4,1,1,4,3],[3,.99,4,3,12,11],[1,.09,2,2,7,7]])
        cues = context(rows,[1,11])
        np.testing.assert_array_equal(cues,[0.,.7])
        rows[2,1] = 0.
        rows[:,2:] *= 3.
        np.testing.assert_array_equal(cues,context(rows,[1,11]))
        with self.assertRaises(ValueError):
            context(rows,[1,11,11])

    def test_classifier_uses_training_examples(self):
        labels = np.repeat(np.arange(len(DOMAINS)),10)
        x = np.eye(len(DOMAINS))[labels]
        p = classification(x,classifier(x,labels))
        np.testing.assert_array_equal(p.argmax(1),labels)
        np.testing.assert_allclose(p.sum(1),np.ones(len(p)))
        with self.assertRaises(ValueError):
            classifier(x[:-10],labels[:-10])

    def test_no_source_metadata_for_inference(self):
        rows = np.array([[2,.8,5,5,15,15]])
        cue = np.zeros(1)
        base = np.zeros((4,len(SELF)))
        expert = {k:base.copy() for k in DOMAINS}
        expert['pandora'][:,0] = .1
        model = dict(pooled=base,classifier=np.zeros((2,4)),known=expert,excluded=expert)
        x = np.ones((1,len(SELF)))
        out = adjust(rows,100,50,x,cue,model,'soft')
        np.testing.assert_allclose(out,rows[:,2:]+.25)
        with self.assertRaises(ValueError):
            adjust(rows,100,50,x,cue,model,'soft',diagnostic_source='pandora')
        with self.assertRaises(ValueError):
            adjust(rows,100,50,x,cue,model,'known')
        expected = adjust(rows,100,50,x,cue,model,'known',diagnostic_source='pandora')
        np.testing.assert_allclose(expected,rows[:,2:]+1.)
