import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.erp_tiny import view_study as study


class TestViewStudy(unittest.TestCase):
    def test_probe_split_and_default_layout(self):
        first, series = Path('first'), Path('rest')
        jobs = list(study.probes(first, series))
        self.assertEqual([r[0] for r in jobs], [3407, 3408, 3409] * 2)
        self.assertEqual(jobs[0][3], first / 'probe_rb_context_stages')
        self.assertEqual(jobs[-1][3], series / 'probe_rb_tight_stages_3409')
        self.assertEqual(sum(r[3].parent == first for r in jobs), 1)
        self.assertEqual(len({r[1] for r in jobs}), 6)
        self.assertTrue(all(r[3].parent == series for r in study.probes(series, series)))

    def test_cpu_plan(self):
        root, out, series = map(Path, ('original', 'study', 'probes'))
        kept = list(study.steps(root, None, None, out))
        self.assertEqual([x[0] for x in kept], ['view_kept_study', 'view_kit'])
        full = list(study.steps(root, series, series, out))
        self.assertEqual(len(full), 12)
        self.assertEqual(full[:2], kept)
        self.assertTrue(all(x[-3:] == ('student', 'four', 'dual') for x in full[2:8]))
        self.assertTrue(all(x[-1] == '--complete' for x in full[8:11]))
        self.assertEqual(full[-1][0], 'view_strata')
        with self.assertRaises(ValueError):
            study.run(root, out, first=series, check_only=True)

    @patch.object(study, 'inputs', return_value={'views': 'unchanged'})
    @patch.object(study.subprocess, 'run')
    def test_dry_run_and_resume_guards(self, execute, _inputs):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / 'study'
            study.run(Path(tmp), out, check_only=True)
            self.assertFalse(out.exists())
            out.mkdir()
            prior = out / 'existing.txt'
            prior.write_bytes(b'preserve')
            with self.assertRaises(ValueError):
                study.run(Path(tmp), out)
            (out / 'study_inputs.json').write_text(json.dumps({'views': 'old'}), encoding='utf8')
            with self.assertRaises(ValueError):
                study.run(Path(tmp), out)
            self.assertEqual(prior.read_bytes(), b'preserve')
            execute.assert_not_called()

    def test_reject_partial_results(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            d = out / 'kept'
            d.mkdir()
            for key, n in [('results', 42), ('contrasts', 83)]:
                with (d / ('kept_' + key + '.csv')).open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['index'])
                    writer.writerows([[i] for i in range(n)])
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                study.validate_reports(out, False)
            with (d / 'kept_contrasts.csv').open('a') as f:
                f.write('83\n')
            (d / 'view_kit.zip').write_bytes(b'example')
            self.assertEqual(len(study.validate_reports(out, False)), 3)


if __name__ == '__main__':
    unittest.main()
