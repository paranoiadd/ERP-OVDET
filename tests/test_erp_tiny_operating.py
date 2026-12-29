"""Exercise FROC thresholds including ties and repeated panoramas."""
import unittest

import numpy as np

from tools.erp_tiny.operating import differences, points


class OperatingTests(unittest.TestCase):
    def test_threshold_group_is_indivisible(self):
        values = points([0, 1, 0, 0, 1], [.6, .7, .9, .7, .7], [0, 1, 1, 0, 0],
                        [1, 1], [[1, 1]], budgets=(0., .5, 1., 1.5))
        self.assertEqual(values['tp'].tolist(), [[1, 1, 2, 2]])
        self.assertEqual(values['fp'].tolist(), [[0, 0, 2, 3]])
        np.testing.assert_allclose(values['threshold'], [[.9, .9, .7, .6]])

    def test_repeat_one_image_and_drop_another(self):
        cases = np.array([[1, 1], [3, 0], [0, 2]])
        values = points([1, 0, 1], [.95, .7, .5], [0, 1, 1], [1, 2], cases, (.5, 1.))
        self.assertEqual(values['tp'].tolist(), [[2, 2], [3, 3], [0, 2]])
        self.assertEqual(values['fp'].tolist(), [[1, 1], [0, 0], [0, 2]])
        np.testing.assert_allclose(values['sensitivity'][:, 0], [200./3, 100., 0.])
        self.assertTrue(np.isinf(values['threshold'][2, 0]))

    def test_no_results(self):
        values = points([], [], [], [1, 0], [[1, 1]], (0., 1.))
        self.assertEqual(values['tp'].tolist(), [[0, 0]])
        self.assertTrue(np.all(np.isinf(values['threshold'])))

    def test_paired_differences_follow_the_same_scene_draw(self):
        counts = np.array([[1, 1], [3, 0], [0, 3]])
        ref = points([0], [.9], [1], [1,2], counts, (0.,))
        alt = points([1,1], [.8,.5], [1,1], [1,2], counts, (0.,))
        rows = differences({'a':ref,'b':alt}, [('a','b'), ('a','b'), ('a','x')], slice(1,None), (0.,))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['delta_tp'],1)
        self.assertEqual(rows[0]['delta_pp'],33.33333)
        self.assertEqual((rows[0]['low'],rows[0]['high']), (-95.,95.))
        self.assertEqual(rows[0]['draws'],2)

    def test_matches_literal_resampling(self):
        rng = np.random.default_rng(3407)
        scores = rng.integers(1, 30, size=72)/30.
        image = rng.integers(0, 12, len(scores))
        hit = rng.random(len(image)) < .2
        weights = rng.multinomial(12, np.full(12, 1./12), 134)
        gt = np.bincount(image[hit], minlength=12)+1
        budgets = (0., .5, 1., 1.7, 4.)
        p = points(image, scores, hit, gt, weights, budgets)
        for row, w in enumerate(weights):
            x = np.repeat(scores, w[image])
            y = np.repeat(hit, w[image])
            for j, budget in enumerate(budgets):
                cutoff = x[~y]
                allowed = int(sum(w)*budget)
                keep = x > np.sort(cutoff)[::-1][allowed] if len(cutoff) > allowed else x >= 0
                self.assertEqual(p['tp'][row, j], int(y[keep].sum()))
                self.assertEqual(p['fp'][row, j], int((~y[keep]).sum()))

    def test_invalid_population(self):
        for hit, gt, weights in (([True], [0], [[1]]), ([False], [1], [[0]]),
                                 ([True], [1], [[-1]]), ([True], [1], [[.5]])):
            with self.assertRaises(ValueError):
                points([0], [.4], hit, gt, weights)


if __name__ == '__main__':
    unittest.main()
