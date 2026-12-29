import unittest
import numpy as np

from tools.erp_tiny.box_export import corners


class CoordinateExport(unittest.TestCase):
    def test_quantize_xyxy_before_subtraction(self):
        row = dict(image_id=7,category_id=5,score=.5,bbox=[2000.20022,72.5,4.05238,8.315])
        result, = corners([row])
        self.assertEqual(result['score'],row['score'])
        self.assertEqual(result['image_id'],7)
        self.assertEqual(result['category_id'],5)
        left=float(np.float32(2000.20022))
        right=float(np.float32(2000.20022+4.05238))
        self.assertEqual(result['bbox'][2],right-left)
        self.assertNotEqual(result['bbox'][2],float(np.float32(4.05238)))
        self.assertEqual(row['bbox'][2],4.05238)
        self.assertEqual(corners([result]),[result])

    def test_refuse_score_changes(self):
        with self.assertRaises(ValueError):
            corners([dict(bbox=[3.,4.,5.,6.],score=.311111)])
        with self.assertRaises(ValueError):
            corners([dict(bbox=[4.,4.,0.,6.],score=.5)])
