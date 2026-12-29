"""No validation labels are used to estimate the contextual score adjustment."""
import unittest
import numpy as np

from tools.erp_tiny.context import Context, presence
from tools.erp_tiny.frozen_context import calibrate
from tools.erp_tiny.reliability import classify


class Semantics(unittest.TestCase):
    def setUp(self):
        data = np.array([[0.,1.,1.,0.,0.]]*20+[[0.,0.,0.,1.,0.]]*20)
        self.model = Context.estimate(data, 'all', {2, 3, 4})
        self.rows = np.array([[1., .80, 1., 1., 8., 8.], [2., .7, 7., 7., 8., 8.]])

    def test_support_excludes_target_class(self):
        weights = self.model.weights(self.rows[:1])
        self.assertEqual(weights[1], 1.)
        self.assertEqual(weights[2], 1.)
        self.assertEqual(weights[4], 1.)
        self.assertLess(weights[3], 1.)
        self.assertTrue(np.array_equal(self.model.weights(self.rows[:0]), np.ones(5)))

    def test_no_change_to_global_detections(self):
        original = self.rows.copy()
        detail = np.array([[3., .75, 2., 2., 5., 8.]])
        gated = self.model.apply(self.rows, detail)
        np.testing.assert_array_equal(original, self.rows)
        np.testing.assert_array_equal(gated[:, 2:], detail[:, 2:])
        self.assertTrue(.75/8 <= gated[0, 1] < .75)
        self.assertEqual(detail[0, 1], .75)
        with self.assertRaises(ValueError):
            self.model.apply(self.rows, np.zeros((1,6)))

    def test_zero_and_one_based_labels_match(self):
        detail = np.array([[3., .75, 2., 2., 5., 8.]])
        delta = np.array([[1., 0., 0., 0., 0., 0.]])
        expected = self.model.apply(self.rows, detail)
        result = calibrate(self.model, self.rows-delta, detail-delta)
        np.testing.assert_array_equal(result+delta, expected)
        empty = np.empty((0, 6))
        self.assertEqual(calibrate(self.model, empty, empty).shape, (0, 6))

    def test_presence_is_binary(self):
        train = dict(images=[dict(id=9)], categories=[dict(id=1), dict(id=2)],
                     annotations=[dict(image_id=9, category_id=1)]*4)
        teacher = dict(train, annotations=[dict(image_id=9, category_id=2, score=.20, views=['a', 'b'])]*8)
        np.testing.assert_array_equal(presence(train, teacher, {2}), [[0., 1., 1.]])
        teacher['annotations'][0]['views'] = ['a', 'a']
        np.testing.assert_array_equal(presence(train, teacher, {2}), [[0., 1., 0.]])
        with self.assertRaises(ValueError):
            presence(train, teacher, {1})

    def test_diagnostic_assignment(self):
        labels = np.array([3, 4])
        self.assertEqual(classify(np.array([.8,.9]), labels, 3, True), 'matched')
        self.assertEqual(classify(np.array([.8,.9]), labels, 3, False), 'repeated')
        self.assertEqual(classify(np.array([.4,.6]), labels, 3, False), 'other_class')
        self.assertEqual(classify(np.array([.3,.1]), labels, 3, False), 'imprecise')
        self.assertEqual(classify(np.array([]), np.array([]), 3, False), 'unexplained')


if __name__ == '__main__':
    unittest.main()
