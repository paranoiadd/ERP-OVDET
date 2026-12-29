import unittest
from types import SimpleNamespace

import numpy as np

from tools.erp_tiny.anchor import POLICIES, combine, corroborate, view_votes
from tools.erp_tiny.consensus import pairs
from tools.erp_tiny.cross_model import SETTINGS, mix


class Agreement(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[1,.7,0,0,10,10],[2,.4,20,5,29,20],[2,.3,60,50,80,70]])
        self.b = np.array([[2,.5,21,5,29,20],[1,.8,50,0,60,10]])
        self.flags = np.array([True,False])
        self.novel = np.array([2])
        self.teacher = [dict(category_id=2,score=.5,bbox=[21,5,8,15],views=['erp','right']),
                        dict(category_id=1,score=.8,bbox=[50,0,10,10],views=['left','right'])]

    def apply(self,name,a=None,b=None,context=None):
        a,b = self.a if a is None else a,self.b if b is None else b
        identity = SimpleNamespace(novel=self.novel,adjust=lambda x,c,w,h:x.copy())
        context = identity if context is None else context
        return combine(a,b,a,100,90,name,dict.fromkeys(('global','sector','shuffle'),context),
                       (pairs(a,b),{}),self.flags)

    def test_teacher_alignment_and_independence(self):
        actual = view_votes(self.b,self.teacher[::-1])
        np.testing.assert_array_equal(actual,self.flags)
        np.testing.assert_array_equal(view_votes(self.b[::-1],self.teacher),self.flags[::-1])
        copy = self.b.copy()
        scored = corroborate(self.b,actual)
        self.assertAlmostEqual(scored[0,1],.60)
        self.assertEqual(scored[1,1],.80)
        np.testing.assert_array_equal(copy,self.b)
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            view_votes(self.b,2*self.teacher)
        with self.assertRaisesRegex(ValueError,'cannot reproduce'):
            view_votes(self.b,self.teacher[:1])

    def test_unprotected_control_and_supported_scores(self):
        raw = mix(self.a,self.b,100,90,SETTINGS['anchor'],self.novel,(pairs(self.a,self.b),{}))
        np.testing.assert_array_equal(raw,self.apply('anchor'))
        y = self.apply('vote_guard')
        np.testing.assert_array_equal(y[0],self.a[0])
        self.assertEqual(len(y),3)
        self.assertAlmostEqual(y[1,1],.60+.35*.40*.40)
        self.assertAlmostEqual(y[2,1],.01+.09*.3)
        np.testing.assert_array_equal(self.b,self.apply('teacher'))

    def test_reserved_slots_survive_a_full_student_and_stronger_rivals(self):
        a = np.tile(self.a[:1],(100,1))
        for m,policy in POLICIES.items():
            if policy.guard:
                np.testing.assert_array_equal(self.apply(m,a=a),a)
        context = SimpleNamespace(novel=self.novel,adjust=lambda x,c,w,h:c)
        np.testing.assert_array_equal(self.apply('teacher_self',context=context),self.b)
        np.testing.assert_array_equal(self.apply('teacher_scene',context=context),self.a)
