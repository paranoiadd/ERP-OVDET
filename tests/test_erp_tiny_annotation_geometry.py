import unittest

import numpy as np

from tools.erp_tiny.annotation_geometry import parameters
from tools.erp_tiny.calibration_kit import pack
from tools.erp_tiny.panorama_calibrate import Calibrator, validate
from tools.erp_tiny.router_series import stages


class GeometryTransfer(unittest.TestCase):
    def setUp(self):
        self.model = dict(domains=['indoor','360datasets','pandora','OSV'],models={
            'student':{'sphere':np.zeros((4,2,4))},'teacher':{'sphere':np.ones((4,2,4))}})

    def test_geometry_not_dictionary_order(self):
        apply = lambda name:parameters(self.model,'student','sphere',name)[:,0,:]
        np.testing.assert_equal(apply('projected')[:,0],[1,0,1,0])
        np.testing.assert_equal(apply('planar')[:,0],[0,1,0,1])
        np.testing.assert_equal(apply('center')[:,:2]+apply('size')[:,:2],apply('projected')[:,:2])
        np.testing.assert_equal(apply('center')+apply('size'),apply('projected'))
        np.testing.assert_equal(apply('own')+apply('teacher'),np.ones((4,4)))
        np.testing.assert_equal(parameters(self.model,'teacher','sphere','projected'),1.)
        with self.assertRaises(ValueError):
            parameters(self.model,'student','sphere','use_annotation')

    def test_confidence_feature_before_vs_after_fusion(self):
        class Inspect(Calibrator):
            def probabilities(self,bands,parents,role):
                self.raw = parents[0]['score']
                return [1.,0.,0.,0.]

            def revise(self,role,probability,objects,w,h):
                self.box_score = objects[0]['score']
                return [objects[0]['bbox']]

        proc = Inspect.__new__(Inspect)
        proc.novel = {5}
        parent = dict(image_id=3,category_id=5,score=.91,bbox=[1,2,7,8])
        reranked = dict(parent,score=.08)
        for use in (False,True):
            proc.use_output = use
            out = proc.image(np.zeros((18,36,3),np.uint8),[reranked],sources={'student':[parent]})
            self.assertEqual(proc.raw,.91)
            self.assertEqual(proc.box_score,.08 if use else .91)
            self.assertEqual(out,[reranked])
        with self.assertRaises(ValueError):
            validate(dict(parent,bbox=[10,1,50,5]),36,18)
        with self.assertRaises(ValueError):
            proc.image(np.zeros((18,36,3),np.uint8),[reranked],
                       sources={'student':[parent],'teacher':[parent]})

    def test_frozen_inputs_and_package(self):
        self.assertEqual(stages('frames',3407,True,True)[1]['projected'],'ag_student')
        self.assertEqual(stages('whole',3409,True,True)[1]['bands'],'ag_whole_3409_bands')
        self.assertEqual(pack({'a':b'1','b':b'2'}),pack({'b':b'2','a':b'1'}))
