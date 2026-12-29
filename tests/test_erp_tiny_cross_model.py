import unittest
import numpy as np

from tools.erp_tiny.cross_model import COLUMNS, VIEWS, DEPTH, SETTINGS, features, mix, prepare, size_gate


class PairedDetectors(unittest.TestCase):
    def setUp(self):
        self.student=np.array([[4,.91,10,20,20,30],[3,.57,100,100,240,260],[4,.51,300,100,306,108]])
        self.teacher=np.array([[4,.7,12,20,22,30],[3,.62,100,110,240,270],[2,.6,600,100,645,140]])
        self.model={tag:{k:np.zeros(len(COLUMNS)) for k in DEPTH} for tag in VIEWS}

    def blend(self,policy,left=None,right=None):
        a=self.student if left is None else left
        b=self.teacher if right is None else right
        return mix(a,b,1333,700,SETTINGS[policy],{4},prepare(a,b,1333,700,self.model))

    def test_features_in_source_coordinates_and_reciprocal_match(self):
        x=features(self.student,self.teacher,1333,700)
        self.assertEqual(x.shape,(3,18))
        np.testing.assert_allclose(x[:,8],[1,1,0])
        np.testing.assert_allclose(x[:,10],[.7,.62,0])
        self.assertEqual(features(self.student[:0],self.teacher,1333,700).shape,(0,18))
        self.assertTrue(np.all(features(self.student,self.teacher[:0],1333,700)[:,8:14]==0))
        np.testing.assert_equal(size_gate(self.student[:,2:],1333,700),[1,0,1])
        with self.assertRaises(ValueError):
            features(np.zeros((1,6)),self.teacher,1333,700)

    def test_coordinates_and_branch_controls(self):
        out=self.blend('scale_box')
        small=out[(out[:,0]==4)&(out[:,2]<100)]
        np.testing.assert_allclose(small[:,2:],[ [10.5,20.,20.5,30.] ])
        np.testing.assert_allclose(out[out[:,0]==3,3],[107.5])
        np.testing.assert_allclose(self.blend('scale')[0,2:],[12.,20.,22.,30.])
        novel=self.blend('novel_box')
        np.testing.assert_equal(novel[novel[:,0]!=4],self.student[self.student[:,0]!=4])
        self.assertNotIn(2,novel[:,0])

    def test_unchanged_inputs_and_empty_detail(self):
        a,b=self.student.copy(),self.teacher.copy()
        for mode in SETTINGS:
            for x,y in ((a,b),(a[:0],b),(a,b[:0]),(a[:0],b[:0])):
                out=self.blend(mode,x,y)
                self.assertLessEqual(len(out),100)
                self.assertTrue(np.all(np.isfinite(out)))
                self.assertTrue(np.all((out[:,1]>.01)&(out[:,1]<=1)))
        np.testing.assert_equal(a,self.student)
        np.testing.assert_equal(b,self.teacher)

    def test_base_protected_even_when_no_slot_remains(self):
        full=np.array([[7,.8,5*i,4,5*i+2,6] for i in range(100)])
        for mode,policy in SETTINGS.items():
            if policy.novel_only:
                np.testing.assert_equal(self.blend(mode,full),full)


if __name__=='__main__':
    unittest.main()
