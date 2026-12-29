import unittest

from tools.erp_tiny.edge_router import cue, infer, load, route


class PortableScene(unittest.TestCase):
    def setUp(self):
        self.images = [dict(id=1,width=200,height=100)]
        self.base = dict(image_id=1,category_id=4,score=.8,bbox=[10,20,20,30])
        self.novel = dict(image_id=1,category_id=7,score=.65,bbox=[90,40,20,10])
        names = ['360datasets','OSV','indoor','pandora']
        def matrix(x):
            return [[x]+[0.]*9 for _ in range(4)]
        def bank(value):
            return dict(classifier=[[0.]*4,[0.,0.,0.,10.]],pooled=matrix(value),
                        known={k:matrix(value if k=='pandora' else 0.) for k in names})
        self.model = dict(base=[4],novel=[7],domains=names,params=dict(cue_floor=.1),
                          models=dict(student=bank(-.05),teacher=bank(.1)))

    def test_only_detected_base_evidence(self):
        self.assertEqual(cue([self.novel], [4], .1),[0.])
        self.assertEqual(cue([self.base,dict(self.base,score=.2)], [4], .1),[.8])
        self.assertEqual(cue([dict(self.base,score=.099)], [4], .1),[0.])
        self.assertAlmostEqual(route([],self.model,'student','soft_transfer')[0][0],.025)
        self.assertAlmostEqual(route([],self.model,'student','projected_transfer')[0][0],.05)
        self.assertAlmostEqual(route([],self.model,'student','pooled')[0][0],-.05)
        self.assertAlmostEqual(route([],self.model,'student','transfer')[0][0],.1)

    def test_transfer_does_not_require_teacher_inference(self):
        rows = [self.base,self.novel]
        ref = infer(self.images,rows,self.model)
        self.assertEqual(ref[0],self.base)
        self.assertEqual(ref[1]['score'],self.novel['score'])
        self.assertGreater(ref[1]['bbox'][0],91.99)
        self.assertEqual(self.novel['bbox'][0],90)
        self.assertLess(infer(self.images,rows,self.model,policy='soft')[1]['bbox'][0],90)
        self.assertEqual(ref,infer([dict(self.images[0],source='OSV',file_name='unused')],rows,self.model))
        self.assertEqual(infer(self.images,[],self.model),[])
        self.assertAlmostEqual(infer(self.images,[self.novel],self.model)[0]['bbox'][0],90.5)

    def test_fusion_uses_original_evidence_and_requires_unique_provenance(self):
        parents = {'student':[self.base,self.novel]}
        ref = infer(self.images,[self.novel],self.model,sources=parents)[0]
        self.assertGreater(ref['bbox'][0],91.99)
        with self.assertRaises(ValueError):
            infer(self.images,[self.novel],self.model,sources={'student':[]})
        with self.assertRaises(ValueError):
            infer(self.images,[self.novel],self.model,sources={**parents,'teacher':[self.novel]})

    def test_reject_unusable_input(self):
        for r in [dict(self.novel,bbox=[0,0,0,3]),dict(self.novel,score=float('nan')),
                  dict(self.novel,image_id=9),dict(self.novel,category_id=72)]:
            with self.assertRaises(ValueError):
                infer(self.images,[r],self.model)
        with self.assertRaises(ValueError):
            infer(self.images,[self.novel]*101,self.model)
        with self.assertRaises(ValueError):
            infer(self.images,[self.novel],self.model,policy='known')
        with self.assertRaises(ValueError):
            load(__file__)
