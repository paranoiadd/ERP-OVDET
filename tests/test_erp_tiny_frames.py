"""Use only Base labels and training pseudo-boxes for frame recovery."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.erp_tiny.frames import supported_ids


class FrameRecovery(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temp.cleanup)
        self.train = Path(temp.name)/'base.json'
        self.teacher = Path(temp.name)/'pseudo.json'
        self.base = dict(images=[dict(id=i, width=200, height=100) for i in range(1, 10)],
                         categories=[dict(id=1), dict(id=2)],
                         annotations=[dict(image_id=1, category_id=1)])
        self.selection = dict(single_min=.35, multi_min=.18, min_side=6)

    def run_case(self, edits=None):
        self.train.write_bytes(json.dumps(self.base).encode())
        boxes = [dict(image_id=i, bbox=[3, 4, 18, 18], views=['erp'], score=.35, category_id=2)
                 for i in range(1, 10)]
        boxes[2]['category_id'] = 1
        boxes[3]['bbox'] = [3, 4, 10, 10]
        boxes[4]['score'] = .34
        boxes[5].update(score=.18, views=['erp', 'band0'])
        boxes[6]['bbox'] = [0, 0, 160, 90]
        boxes[7].update(score=.18, views=['erp', 'erp'])
        boxes[8]['bbox'] = [0, 0, 40, 0]
        data = dict(self.base, annotations=boxes,
                    info=dict(train_sha256=sha256(self.train.read_bytes()).hexdigest()))
        if edits:
            data.update(edits)
        self.teacher.write_bytes(json.dumps(data).encode())
        return supported_ids(self.train, self.teacher, [2], [(200, 100), (100, 50)], self.selection)

    def test_accept_only_usable_extra_frames(self):
        self.assertEqual(self.run_case(), {2, 6})

    def test_different_image_table(self):
        with self.assertRaises(ValueError):
            self.run_case(dict(images=[]))

    def test_refuse_novel_labels(self):
        self.base['annotations'][0]['category_id'] = 2
        with self.assertRaises(ValueError):
            self.run_case()


if __name__ == '__main__':
    unittest.main()
