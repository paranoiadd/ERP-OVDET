import unittest
import numpy as np
from tools.erp_tiny.sector_size import ScalePrior, fraction
from tools.erp_tiny.sector_prior import SectorPrior, QUERIES
from tools.erp_tiny.fit_sector_size import occupancy, targets


class SmallSectorTest(unittest.TestCase):
    def test_scale_gate(self):
        boxes = np.array([[1,1,size+1,size+1] for size in (1,16,24,32,80)],float)
        np.testing.assert_allclose(fraction(boxes,1333,666),[1,1,.5,0,0])
        base = np.array([1])
        novel = np.array([2])
        any_box = SectorPrior('sector',novel,base,np.zeros((2,1)),np.array([1.]))
        small_box = SectorPrior('size_sector',novel,base,np.zeros((2,1)),np.array([-1.]))
        inputs = np.column_stack((np.full(5,2),np.full(5,.5),boxes))
        result = ScalePrior(any_box,small_box).adjust(inputs,np.empty((0,6)),1333,666)
        self.assertLess(result[0,1],.5)
        self.assertEqual(result[2,1],.5)
        self.assertGreater(result[-1,1],.5)
        np.testing.assert_equal(result[:,2:],boxes)

    def test_shuffle_does_not_cross_fit_split_or_class(self):
        keep = np.ones(len(QUERIES),bool)
        groups = {1:[(i,keep,i<6) for i in range(12)],0:[(i,keep,False) for i in range(12)]}
        plain = occupancy(groups,12,2)
        shuffled = occupancy(groups,12,2,True)
        split = occupancy(groups,12,2,True,held=np.arange(12)>=6)
        self.assertEqual(plain.sum(),shuffled.sum())
        self.assertFalse(np.array_equal(shuffled,plain))
        np.testing.assert_equal(split,plain)
        self.assertFalse(shuffled[:,:,0].any())

    def test_shared_teacher_threshold_and_canonical_size(self):
        bank = dict(images=[dict(id=4,width=2000,height=1000)],
                    annotations=[dict(image_id=4,category_id=2,bbox=[10,10,side,side],
                                      score=s,views=v) for side,s,v in
                                 [(40,.18,['a','b']),(60,.35,['a']),(12,.34,['a'])]])
        groups,n = targets(bank,[2])
        self.assertEqual(n,1)
        self.assertEqual([v[-1] for v in groups[0]],[True,False])


if __name__=='__main__':
    unittest.main()
