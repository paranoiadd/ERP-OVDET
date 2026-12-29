import unittest
import numpy as np

from tools.erp_tiny.micro import windows, augment, positive


class Micro(unittest.TestCase):
    im = dict(id=21, width=1920, height=960)

    @staticmethod
    def box(score=.22, views=('z4','z6'), x=100, category=6, w=10):
        return dict(bbox=[x, 460, w, 12], category_id=category, views=list(views), score=score)

    def test_zoom_coverage_and_seam(self):
        for w, h in [(1920, 960), (3840, 2048), (854, 480), (2560, 1280)]:
            views = list(windows(w, h))
            self.assertEqual(len(views), 13)
            for kind in ['z4','z6']:
                count = np.zeros(w, dtype=int)
                for key, v in views:
                    if key != kind:
                        continue
                    self.assertEqual(v.cyclic, w == 2*h)
                    self.assertTrue(v.y <= h/2 < v.y+v.height)
                    count[np.arange(v.x, v.x+v.width)%w] += 1
                self.assertGreaterEqual(count.min(), 1)
                self.assertGreater(count.max(), 1)

    def test_same_zoom_cannot_confirm_itself(self):
        for tags in [('z4',), ('z6','z6')]:
            rows, stats = augment(self.im, [], [self.box(.88, tags)])
            self.assertEqual(rows, [])
            self.assertEqual(stats['insufficient'], 1)
        rows, stats = augment(self.im, [], [self.box(.18), self.box(.179, x=180)])
        self.assertEqual(len(rows), 1)
        self.assertEqual(stats['both_zoom'], 1)
        self.assertTrue(positive(rows[0]))

    def test_original_positive_is_immutable(self):
        original = [dict(self.box(.45, ['erp']), image_id=21)]
        out, stats = augment(self.im, original, [self.box(.85, x=101),
                                                 self.box(.9, x=99, category=5)])
        self.assertEqual(out, original)
        self.assertEqual(stats['existing'], 1)
        self.assertEqual(stats['conflict'], 1)
        self.assertEqual(original[0]['score'], .45)

    def test_duplicate_guard_checks_every_overlap(self):
        old = [self.box(.12, ['erp']), self.box(.8, ['left'], x=102)]
        self.assertEqual(augment(self.im, old, [self.box()])[0], old)

    def test_promote_weak_original_only_with_separate_support(self):
        weak = [dict(self.box(.21, ['erp']), image_id=21)]
        out, stats = augment(self.im, weak, [self.box(.13, ['z4'], x=101)])
        self.assertEqual(out[0]['score'], .21)
        self.assertEqual(out[0]['bbox'][0], 101)
        self.assertEqual(out[0]['views'], ['erp','z4'])
        self.assertEqual(stats['promoted'], 1)
        self.assertEqual(stats['old_support'], 1)
        self.assertFalse(positive(weak[0]))
        out, _ = augment(self.im, weak, [self.box(.8, ['z6'], x=106)])
        self.assertEqual(out, weak)

    def test_reject_wrong_support_or_tiny_noise(self):
        with self.assertRaises(ValueError):
            augment(self.im, [], [self.box(.30, ['erp','z4'])])
        out, counts = augment(self.im, [], [self.box(.90, w=1)])
        self.assertEqual(out, [])
        self.assertEqual(counts['size'], 1)
