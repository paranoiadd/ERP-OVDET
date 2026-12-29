import io
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

import numpy as np

from tools.erp_tiny import experiment_release as release
from tools.erp_tiny.resolution_infer import ResolutionPredictor, replace, sources, to_array
from tools.erp_tiny.resolution_validate import compare
from tools.erp_tiny.teacher_resolution import POLICY, combine, fraction, restore


class TestResolution(unittest.TestCase):
    def setUp(self):
        self.head = np.array([[5,.05,10.,20.,17.,26.],[5,.03,30.,40.,38.,48.],
                              [5,.01,80.,100.,90.,110.],[5,.04,300.,120.,380.,200.]])
        self.alt = np.array([[5,.8,11.,20.,18.,26.],[5,.85,30.,40.,38.,48.],
                             [5,.9,200.,210.,205.,215.],[5,.95,301.,120.,381.,200.]])
        self.teacher = np.array([True,False,False,True])
        self.raw = np.array([.8,.27,.01,.9])

    def run_policy(self,key):
        return combine(self.head,self.alt,self.teacher,self.raw,1333,800,key)

    def test_factorial_controls(self):
        old = self.head.copy()
        for key in POLICY:
            out,report = self.run_policy(key)
            self.assertTrue(np.array_equal(self.head,old))
            self.assertEqual(out.shape,old.shape)
            self.assertTrue(np.array_equal(out[3],old[3]))
            self.assertEqual(report['replaced'],int(POLICY[key].candidates))
            self.assertEqual(report['changed_boxes'],int(POLICY[key].coordinate))
            self.assertEqual(out[2,2],200. if POLICY[key].candidates else 80.)
            self.assertEqual(out[0,1]>.05,key=='agree')
            if key in ('tiny','joint','boxes','agree'):
                self.assertAlmostEqual(out[1,1],.09)
            if key in ('swap','identity','opposite'):
                self.assertEqual(out[1,1],.03)
            if key=='identity':
                np.testing.assert_array_equal(out,self.head)

    def test_teacher_slots_and_mismatches(self):
        alt = self.alt.copy()
        alt[:,0] = 25
        out,report = combine(self.head,alt,np.ones(4,bool),self.raw,1333,800,'agree')
        np.testing.assert_array_equal(out,self.head)
        self.assertEqual(report['supported'],0)
        with self.assertRaises(ValueError):
            combine(self.head,alt,self.teacher.astype(int),self.raw,1333,800,'agree')
        with self.assertRaises(ValueError):
            combine(self.head,alt,self.teacher,self.raw*3.,1333,800,'agree')
        with self.assertRaises(ValueError):
            fraction(alt,1333,800,'not_a_gate')

    def test_resolution_equivariance(self):
        w = fraction(self.head,1333,800,'tiny')
        np.testing.assert_allclose(w+fraction(self.head,1333,800,'opposite'),1.)
        other = self.head.copy()
        other[:,2:] *= 2
        np.testing.assert_array_equal(w,fraction(other,2666,1600,'tiny'))
        np.testing.assert_allclose(restore(np.array([.25,.9,0.]),np.array([1.,.1,.6]),np.ones(3)),
                                   [.5,.9,0.])

    def test_origin_exact_and_no_stale_fields(self):
        first = dict(image_id=101,category_id=5,bbox=[4.,3.,5.,5.],score=.31,query=7)
        base = dict(first,category_id=2)
        mixed = [dict(first,score=.15),base]
        positions,old = to_array(mixed,{5})
        self.assertEqual(positions,[0])
        flags,vals = sources(mixed,positions,[first],[])
        self.assertFalse(flags[0])
        self.assertAlmostEqual(vals[0],.31)
        with self.assertRaises(ValueError):
            sources(mixed,positions,[first],[first])
        with self.assertRaises(ValueError):
            sources(mixed,positions,[dict(first,image_id=99)],[])
        new = old.copy()
        new[0,1:] = [.8,11.,12.,14.,18.]
        revised = replace(mixed,positions,old,new,{5})
        self.assertEqual(revised[1],base)
        self.assertEqual(revised[0]['bbox'],[11.,12.,3.,6.])
        self.assertNotIn('query',revised[0])
        self.assertEqual(compare(revised,revised),(0.,0.))
        with self.assertRaises(ValueError):
            compare(revised,mixed)
        self.assertEqual(to_array([],{5})[1].shape,(0,6))

    def test_reject_missing_branch_before_calibration(self):
        model = object.__new__(ResolutionPredictor)
        model.novel,model.recovery = {5},'standard'
        bgr = np.zeros((32,64,3),np.uint8)
        with self.assertRaises(ValueError):
            model.image(bgr,[],mixed=[],teacher=[])
        with self.assertRaises(ValueError):
            model.image(bgr,[],extra=[dict(image_id=1,category_id=2,score=.5,bbox=[2.,2.,3.,3.])])
        with self.assertRaises(ValueError):
            model.image(bgr.astype(float),[])


class TestExperimentArchive(unittest.TestCase):
    def test_paths(self):
        for path in ['../x','name//two','/home/x','C:/root','work/.session','a/ops_local.py',
                     'data/secret.pem','tools/model.pth','d/predictions.bbox.json','logs/out.log',
                     'a/private_key','name\\bad','bad./readme','a/credential.ini','bad\nreadme']:
            with self.subTest(path=path),self.assertRaises(ValueError):
                release.check_name(path)
        release.check_name('tools/erp_tiny/resolution_infer.py')

    def test_local_training_inputs(self):
        files = list(release.training_inputs())
        self.assertEqual(len(set(files)),len(files))
        self.assertTrue(all(k.is_file() for k in files))
        names = {f.name for f in files}
        self.assertTrue({'world_full.py','world_boxes.py','erp_transfer.py','erp_regions.py',
                         'baron_kd_r50_fpn_erp_v2_baseline.py','iter_based_runtime.py'}<=names)

    def test_portable_report(self):
        src = b'# Results\n[table](jobs.csv) [a](abc_1/console.log) [b](events.log) [docs](other.md)'
        report = release.portable_text('run/RUNS.md',src)
        self.assertIn(b'[table](jobs.csv) a b [docs](other.md)',report)
        self.assertIn(b'console.log',report)
        self.assertEqual(src,release.portable_text('tools/erp_tiny/x.py',src))
        path = (release.CONFIG/'DESIGN.md').as_posix()
        source = b'# Study\n[labels](../../../../data/four_datasets_merge/releases/v2/manifests/split_rules.json)'
        self.assertNotIn(b'[labels](',release.portable_text(path,source))
        self.assertEqual(report,release.portable_text('run/RUNS.md',report))

    def test_checksums_and_missing_artifacts(self):
        def package(corrupt='',remove=None):
            target = io.BytesIO()
            payload = {'run/'+k:b'test' for k in release.REQUIRED}
            payload['run/versions.json'] = b'{}'
            payload['tools/module.py'] = b'pass'
            for name in ('calibration_kit','resolution_kit','pair_kit'):
                payload['run/'+name+'.json'] = json.dumps({'sha256':release.hashes(b'test')}).encode()
            if remove:
                del payload[remove]
            entries = {k:release.hashes(v) for k,v in payload.items()}
            meta = dict(experiment='run',files=entries,runtime={'tools/module.py':entries['tools/module.py']})
            with ZipFile(target,'w') as z:
                for k,v in payload.items():
                    release.add(z,k,b'changed' if k==corrupt else v)
                release.add(z,'ERP_RELEASE.json',json.dumps(meta).encode())
            target.seek(0)
            return target
        self.assertGreater(release.verify(package()),10)
        with self.assertRaises(ValueError):
            release.verify(package('run/jobs.csv'))
        with self.assertRaises(ValueError):
            release.verify(package(remove='run/resolution_kit.zip'))


if __name__=='__main__':
    unittest.main()
