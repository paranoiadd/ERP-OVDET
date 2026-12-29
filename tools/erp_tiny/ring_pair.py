"""Optional texture routing on top of the unpacked pair kit. Uses no dataset metadata or GT."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import cv2
import numpy as np

try:
    from .pair_infer import DetectorPair, check, decode, group_rows, verify_world
    from .panorama_calibrate import Calibrator
    from .ring_gate import RingGate
except ImportError:
    from pair_infer import DetectorPair, check, decode, group_rows, verify_world
    from panorama_calibrate import Calibrator
    from ring_gate import RingGate


MODEL = '194617d1b8e0dd02d5e1ed71fbdb6f8c5d3ac18f6445b9510e45e52fd13777ea'


class TextureCalibrator(Calibrator):
    def __init__(self,tables,path,method):
        super().__init__(tables,'sphere','bands','projected')
        raw = Path(path).read_bytes()
        check(sha256(raw).hexdigest()==MODEL,'frozen gate changed')
        doc = json.loads(raw)
        check(doc['domains']==self.ray['domains'] and method in doc['models'],'incompatible expert order')
        self.router = RingGate(doc['models'][method])

    def probabilities(self,bands,parents,role):
        # The descriptor is computed on native scanlines before downsampling for the legacy style branch.
        return bands

    def image(self,bgr,rows,*,origin='student',sources=None,appearance=None):
        return super().image(bgr,rows,origin=origin,sources=sources,appearance=self.router.image(bgr))


class TexturePair(DetectorPair):
    def __init__(self,tables,gate_model,method='combined'):
        super().__init__(tables,recovery='confident',gate='bands')
        self.post.cal = TextureCalibrator(tables,gate_model,method)


def run(tables,gate_model,images,image_root,native,student,protected,world,output,method):
    cv2.setNumThreads(1)
    check(not output.exists(),'choose a new output file')
    predictor = TexturePair(tables,gate_model,method)
    meta = json.loads(images.read_bytes())
    if isinstance(meta,dict):
        meta = meta['images']
    index = {im['id']:im for im in meta}
    check(len(meta)==len(index)>0,'duplicate or empty image list')
    doc = json.loads(world.read_bytes())
    names = [r['name']for r in sorted(json.loads((tables/'classes.json').read_bytes()),key=lambda x:x['id'])]
    verify_world(doc,meta,names)
    inputs = {}
    for k,p in [('native',native),('student',student),('protected',protected)]:
        rows = json.loads(p.read_bytes())
        inputs[k] = {i:[rows[j]for j in indices]for i,indices in group_rows(rows,index).items()}
    out = []
    for i,im in index.items():
        obs = doc['predictions'][im['file_name']]
        img = decode(image_root,im)
        check(obs['shape']==list(img.shape[:2]) and
              sha256((image_root/im['file_name']).read_bytes()).hexdigest()==obs['image_sha256'],
              'teacher inputs changed')
        out.extend(predictor.image(img,i,detections=obs['detections'],**{k:v.get(i,[])for k,v in inputs.items()}))
    with output.open('xb') as f:
        f.write(json.dumps(out,allow_nan=False,separators=(',',':')).encode())
    print(len(index),len(out),method,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    for k in ('tables','gate-model','images','image-root','native','student','protected','world','output'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--method',choices=('combined','bands'),default='combined')
    run(**vars(cli.parse_args()))
