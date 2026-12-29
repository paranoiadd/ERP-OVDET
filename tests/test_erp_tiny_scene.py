import unittest

import numpy as np

from tools.erp_tiny.scene import SceneDemand


class SceneRouting(unittest.TestCase):
    def setUp(self):
        im=[dict(id=i,width=2000,height=1000) for i in range(8)]
        gt=[dict(image_id=i,category_id=(1 if i<4 else 2),bbox=[0,0,60,60]) for i in range(8)]
        gt.extend(dict(image_id=i,category_id=3,bbox=[0,0,8,8]) for i in range(4))
        self.router=SceneDemand.estimate(im,gt,4)
        self.a=np.array([[1.,.8,100,100,160,160],[2.,.2,300,100,360,160]])

    def test_unseen_and_unresolved_anchors_abstain(self):
        self.assertEqual(self.router.effect[3],0)
        self.assertEqual(self.router.effect[4],0)
        self.assertEqual(self.router.score(self.a[:0],2000,1000),0)
        tiny=np.array([[1.,1.,0.,0.,12.,12.]])
        self.assertEqual(self.router.score(tiny,2000,1000),0)
        self.assertEqual(self.router.decide(tiny,2000,1000),'large')

    def test_scores_and_branch_guards(self):
        router=self.router
        a=self.a
        self.assertEqual(router.decide(a,1280,720),'native')
        self.assertEqual(router.decide(a,3840,2048),'triple')
        self.assertEqual(router.decide(a,2000,1000),'adjacent')
        self.assertEqual(router.decide(a[1:],2000,1000),'large')
        self.assertAlmostEqual(router.score(a,2000,1000),
                               router.score(np.vstack([a,a,a]),2000,1000))
        self.assertAlmostEqual(router.score(a,2000,1000),
                               router.score(a-[1,0,0,0,0,0],2000,1000,True))
        with self.assertRaises(ValueError):
            router.score(a-[1,0,0,0,0,0],2000,1000)


if __name__=='__main__':
    unittest.main()
