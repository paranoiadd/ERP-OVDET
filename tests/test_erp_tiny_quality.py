import unittest
from unittest.mock import patch
import json
from pathlib import Path

import numpy as np

from tools.erp_tiny.fit_quality import labels, learn, training_records, weight_by_class, log_loss
from tools.erp_tiny.quality import (COLUMNS, ENDS, MODES, REFERENCE, TRAIN_SHA,
                                    features, rank, load_table, vote)


class Quality(unittest.TestCase):
    def setUp(self):
        self.views = ('native', 'large', 'double')
        self.a = np.array([[3., .8, 20, 470, 40, 490], [4., .3, 480, 100, 681, 280]])
        self.empty = np.empty((0, 6))
        self.raw = (self.a, self.empty, self.empty)

    def test_never_counts_self_as_a_repeat(self):
        det = vote(self.raw, self.views, 1920, 960)
        x = features(det, self.raw, self.views, 1920, 960)
        self.assertEqual(x.shape, (2, len(COLUMNS)))
        np.testing.assert_array_equal(x[:, 8:14], 0.)
        self.assertEqual(x[0, COLUMNS.index('latitude')], 0.)
        self.assertGreater(x[1, COLUMNS.index('angular_loss')], 0.)
        np.testing.assert_array_equal(x[:, 0], 1.)
        np.testing.assert_array_equal(rank(det, x, np.zeros(len(COLUMNS))), det)

    def test_spherical_features_disabled_outside_two_to_one(self):
        x = features(self.a, self.raw, self.views, 1920, 1080)
        np.testing.assert_array_equal(x[:, ENDS['repeat']:], 0.)

    def test_class_permutation_preserves_features(self):
        other = np.array([[3., .25, 21, 470, 40, 490], [5., .4, 20, 470, 40, 490]])
        raw = (self.a, other, self.a)
        x = features(self.a, raw, self.views, 1920, 960)
        np.testing.assert_array_equal(x[:, 8], [2., 1.])
        self.assertEqual(x[0, COLUMNS.index('rival')], .4)
        self.assertEqual(x[0, COLUMNS.index('second_score')], .25)
        prior = tuple(z.copy() for z in raw)
        for rows in prior:
            rows[:, 0] = 72-rows[:, 0]
        np.testing.assert_array_equal(features(prior[0], prior, self.views, 1920, 960), x)

    def test_adjustment_only_reorders_bounded_scores(self):
        x = features(self.a, self.raw, self.views, 1920, 960)
        beta = np.zeros(len(COLUMNS))
        beta[0] = -100.
        out = rank(self.a, x, beta)
        p = (.8-.01)/.99
        self.assertAlmostEqual(out[0, 1], .01+.99*p/(3.-2.*p))
        np.testing.assert_array_equal(out[1], self.a[1])
        np.testing.assert_array_equal(out[:, 2:], self.a[:, 2:])
        self.assertEqual(self.a[0, 1], .8)
        shifted = self.a.copy()
        shifted[0, 2] += 1
        with self.assertRaises(ValueError):
            features(shifted, self.raw, self.views, 1920, 960)

    def test_duplicate_is_not_a_second_positive(self):
        gt = np.array([[5, 0, 0, 10, 10]])
        pred = np.array([[6, .9, 0, 0, 10, 10], [5, .8, 0, 0, 6.2, 10], [5, .4, 0, 0, 10, 10]])
        cases = labels(pred, gt)
        np.testing.assert_array_equal(cases.sum(1), [0., 3., 7.])
        np.testing.assert_array_equal(cases.sum(0), 1.)
        with self.assertRaises(ValueError):
            labels(pred[::-1], gt)

    def test_condition_on_repeats_not_the_class_identifier(self):
        rng = np.random.default_rng(301)
        n = 500
        x = rng.normal(size=(n, len(COLUMNS)))
        x[:, 0] = 1.
        y = np.column_stack(((x[:, 8] > 0)*.6, (x[:, 8] > 0)*1.))
        classes = np.where(x[:, 6] > 0., 1, 4)
        model = learn(x, y, classes)
        self.assertLess(log_loss(x @ model['repeat'], y[:, 0]).mean(),
                        log_loss(x @ model['score'], y[:, 0]).mean()-.03)
        self.assertGreater(model['repeat'][8], 0.)
        self.assertGreater(model['loose'][8], model['repeat'][8])
        self.assertAlmostEqual(weight_by_class(classes).mean(), 1.)
        for k, end in ENDS.items():
            np.testing.assert_array_equal(model[k][end:], 0.)

    def test_holdout_excludes_novel_supervision(self):
        groups, novel, annotations = training_records()
        self.assertEqual((len(groups), len(novel), len(annotations)), (2865, 18, 2731))
        self.assertTrue(any(groups.values()) and not all(groups.values()))
        self.assertFalse({a[0] for rows in annotations.values() for a in rows}.intersection(novel))

    def test_trained_table_checks_schema_and_digest(self):
        row = dict(train_sha256=TRAIN_SHA, reference_sha256=REFERENCE, images=2865, columns=COLUMNS,
                   delta={k: [0.]*len(COLUMNS) for k in MODES})
        with patch.object(Path, 'read_bytes', return_value=json.dumps(row).encode()):
            coef, digest = load_table('test.json')
            self.assertEqual(len(digest), 64)
            self.assertEqual(set(coef), set(MODES))
            with self.assertRaises(ValueError):
                load_table('test.json', expected='deadbeef')
        row['delta']['repeat'][-1] = 1.
        with patch.object(Path, 'read_bytes', return_value=json.dumps(row).encode()):
            with self.assertRaises(ValueError):
                load_table('test.json')
