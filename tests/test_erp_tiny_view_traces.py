import unittest
import numpy as np

from tools.erp_tiny.view_stage_report import trace_tables, trajectory


def fixture():
    # One GT in every mutually exclusive bucket. The second GT illustrates
    # the difference between geometric support and one-to-one assignment.
    def score(n, same=0):
        rows = np.zeros((10,2))
        rows[:n,0] = .5
        rows[:same,1] = .5
        return rows
    rpn = score(8)
    rpn[8,0] = .25
    native = rpn.copy()
    native[6] = 0
    detail = rpn.copy()
    detail[0] = 0
    data = {
        ('union','rpn1000'):rpn,
        ('native','rpn1000'):native,
        ('magnified','rpn1000'):detail,
        ('union','decoded'):score(7,6),
        ('union','nms1000'):score(6,5),
        ('union','nms300'):score(5,4),
        ('union','nms100'):score(4,3),
        ('native','nms100'):score(2,2),
        ('magnified','nms100'):score(3,3),
        ('merged','output'):score(5,2),
    }
    return data,np.arange(10)==0


class TestTrace(unittest.TestCase):
    def test_partition_and_transitions(self):
        data, hit = fixture()
        paths, pairs = trajectory(data,hit)
        self.assertEqual(list(paths),['hit','same_box_unmatched','before_merge','rank101_300',
                         'rank301_1000','before_score_nms','decoded_wrong_top1','rpn_only50',
                         'rpn_only25','no_rpn25'])
        np.testing.assert_array_equal(list(paths.values()),np.eye(10,dtype=bool))
        rows, moves = trace_tables(dict(all=np.ones(10,bool), hits=hit, empty=~np.ones(10,bool)),
                                   data,hit)
        self.assertEqual([r['gt'] for r in rows],[10,1])
        for row in rows:
            self.assertEqual(sum(row[k] for k in paths),row['gt'])
        for row in moves:
            self.assertEqual(sum(row[k] for k in ('both','left_only','right_only','neither')),row['gt'])
        item = next(r for r in moves if r['transition']=='native_vs_detail_rpn' and r['group']=='all')
        self.assertEqual((item['left_only'],item['right_only'],item['both'],item['neither']),(1,1,6,2))
        self.assertEqual(len(moves),2*len(pairs))

    def test_multiclass_and_regression_can_recover_a_proposal(self):
        scores, hit = fixture()
        scores['union','decoded'][3] = 0
        scores['union','decoded'][9] = .6
        paths,pairs = trajectory(scores,hit)
        self.assertTrue(paths['rank101_300'][3])
        self.assertTrue(paths['before_score_nms'][9])
        self.assertTrue(pairs['top1_vs_multiclass'][1][3])
        self.assertFalse(pairs['top1_vs_multiclass'][0][3])
        self.assertTrue(pairs['rpn_vs_decoded'][1][9])
        self.assertFalse(pairs['rpn_vs_decoded'][0][9])

    def test_corrupt_paths_rejected(self):
        for name,index in [(('merged','output'),0),(('union','nms300'),1),
                            (('union','rpn1000'),1),(('magnified','nms100'),2)]:
            scores, hit = fixture()
            scores[name][index] = 0
            with self.subTest(name=name),self.assertRaises(ValueError):
                trajectory(scores,hit)


if __name__=='__main__':
    unittest.main()
