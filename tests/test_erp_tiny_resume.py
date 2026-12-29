"""A restart must not repeat a full experiment, merge incompatible arms or hide missing metrics."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tools.erp_tiny.time_limit import continue_timeout

from tools.erp_tiny.resume90 import history, revised, segments, verify_origin


class TimedOutTraining(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parent = 'f_dense_focus'
        self.folder = self.root/self.parent
        self.job = dict(id=self.parent, config='fresh_dense_focus', source='soco', action='train',
                        seed=3407, steps=90000, minutes=660, profile='native')
        self.plan = dict(queue=[self.job, dict(id='evaluation', source=self.parent),
                                dict(id='unrelated', source='last')], final=False)
        for path in ('curve', 'stamp/vis_data'):
            (self.folder/path).mkdir(parents=True)
        def save(key, obj):
            (self.folder/key).write_text(json.dumps(obj), encoding='utf8')
        save('settings.json', self.job)
        save('run.json', dict(id=self.parent, settings_sha=sha256((self.folder/'settings.json').read_bytes()).hexdigest()))
        save('exit.json', dict(state='failed', rc=124))
        save('collected.json', {})
        self.log = self.folder/'stamp/vis_data/scalars.json'
        for step in [10000,20000]:
            row = {k+'/bbox_mAP'+m: .22 for k in ('Novel','Base') for m in ('','_50','_75','_s','_m','_l')}
            with self.log.open('a', encoding='utf8') as stream:
                stream.write(json.dumps(dict(step=step, **row))+'\n')
            (self.folder/'curve'/f'iter_{step}.bbox.json.gz').write_bytes(gzip.compress(b'[]'))

    def resume(self, **kwargs):
        args = dict(step=20000, digest='a'*64, minutes=440)
        args.update(kwargs)
        return revised(self.plan, self.root, self.parent, **args)

    def test_micro_origin_matches_only_its_own_configuration(self):
        from tools.erp_tiny.time_limit import JOBS
        self.assertTrue({'f_micro_focus', 'f_focus'} <= set(JOBS))
        crop = dict(self.job, id='f_focus_at60000', config='fresh_focus', train_sha='c'*64)
        self.assertEqual(segments(crop), ('f_focus',60000))
        trial = dict(self.job, id='f_micro_focus_at40000', config='fresh_micro_focus',
                     train_sha='f'*64)
        self.assertEqual(segments(trial), ('f_micro_focus',40000))
        with self.assertRaises(ValueError):
            segments(dict(trial,config='fresh_dense_focus'))

    def test_only_pending_dependencies_are_replaced(self):
        plan = self.resume()
        old, job, test, other = plan['queue']
        self.assertEqual(old, self.job)
        self.assertEqual(segments(job), (self.parent, 20000))
        self.assertEqual(verify_origin(self.root, job), (self.folder, 20000))
        self.assertEqual(test['source'], job['id'])
        self.assertEqual(other['source'], 'last')
        self.assertEqual(self.plan['queue'][1]['source'], self.parent)
        self.assertEqual(len(history(self.folder, 20000)), 2)
        self.assertEqual(len(history(self.folder, 10000)), 1)

    def test_do_not_use_a_partial_checkpoint_or_unsafe_name(self):
        for bad in (dict(step=5000), dict(step=90000), dict(step=30000), dict(digest='not-a-hash')):
            with self.subTest(options=bad), self.assertRaises(ValueError):
                self.resume(**bad)
        with self.assertRaises(ValueError):
            revised(self.plan, self.root, '../bad', 20000, 'b'*64, 100)

    def test_do_not_accept_a_different_seed_or_unrelated_failure(self):
        job = self.resume()['queue'][1]
        with self.assertRaises(ValueError):
            verify_origin(self.root, dict(job, seed=3408))
        for status in (dict(state='done', rc=0), dict(state='failed', rc=1)):
            (self.folder/'exit.json').write_text(json.dumps(status), encoding='utf8')
            with self.assertRaises(ValueError):
                self.resume()

    def test_require_uninterrupted_validation_prefix(self):
        self.log.write_bytes(self.log.read_bytes().splitlines()[1]+b'\n')
        with self.assertRaises(ValueError):
            self.resume()

    def archive(self):
        (self.folder/'manifest.json').write_bytes(b'{}')
        archive = self.root/(self.parent+'.zip')
        with ZipFile(archive,'x') as z:
            for f in self.folder.rglob('*'):
                if f.is_file() and f.name!='collected.json':
                    z.write(f,f.relative_to(self.folder).as_posix())
        data = archive.read_bytes()
        rec = dict(size=len(data),sha256=sha256(data).hexdigest())
        (self.folder/'collected.json').write_text(json.dumps(rec),'utf8')
        (self.root/'plan.json').write_text(json.dumps(self.plan),'utf8')

    def test_only_a_verified_timeout_can_trigger_the_once_only_update(self):
        self.archive()
        requests = []
        def lookup(base, name, step):
            requests.append(step)
            return 'a'*64 if step==10000 else None
        output = continue_timeout(self.root, self.parent, lookup)
        self.assertEqual(requests, [20000,10000])
        self.assertEqual(output['queue'][1]['id'], self.parent+'_at10000')
        self.assertEqual(output,json.loads((self.root/'plan.json').read_bytes()))
        with self.assertRaises(ValueError):
            continue_timeout(self.root,self.parent,lookup)

    def test_no_remote_query_or_plan_change_after_a_normal_exit(self):
        (self.folder/'exit.json').write_text('{"state":"done","rc":0}','utf8')
        self.archive()
        original = (self.root/'plan.json').read_bytes()
        self.assertIsNone(continue_timeout(self.root,self.parent,lambda *a:self.fail('remote query')))
        self.assertEqual((self.root/'plan.json').read_bytes(),original)

    def test_modified_proof_fails_closed(self):
        self.archive()
        self.log.write_bytes(b'{}')
        with self.assertRaises(ValueError):
            continue_timeout(self.root,self.parent,lambda *a:self.fail('remote query'))
        self.assertEqual(json.loads((self.root/'plan.json').read_bytes()),self.plan)
