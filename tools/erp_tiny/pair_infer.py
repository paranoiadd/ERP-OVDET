"""Reproduce the non-CLIP dual detector from student predictions and the teacher's view history."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

try:
    from .anchor import combine, view_votes
    from .consensus import pairs
    from .fusion import by_image, coco_rows, nms
    from .resolution_infer import RECOVERIES, ResolutionPredictor, decode, group_rows, validate
    from .sector_prior import load_table
except ImportError:
    from anchor import combine, view_votes
    from consensus import pairs
    from fusion import by_image, coco_rows, nms
    from resolution_infer import RECOVERIES, ResolutionPredictor, decode, group_rows, validate
    from sector_prior import load_table


SECTOR = '7081cf2ec529a08fefdb3835d26201ec0a684cf5e74706cc9a8a9a67a1485e54'
EMPTY = np.empty((0,6),float)


def check(ok,why):
    if not ok:
        raise ValueError(why)


def verify_world(doc,images,vocabulary):
    info = doc['info']
    check(info['role']=='inference_only' and info['vocabulary']==vocabulary and info['size']==1280
          and info['score_min']==.1,'incompatible teacher vocabulary or evaluation settings')
    files = {im['file_name'] for im in images}
    check(len(files)==len(images) and files==set(doc['predictions']),'different or repeated panoramas')


class DetectorPair:
    def __init__(self,tables,recovery='confident',gate='bands'):
        self.post = ResolutionPredictor(tables,gate=gate,recovery=recovery)
        prior,_ = load_table(Path(tables)/'sector_prior.json','sector',SECTOR)
        check(set(prior.novel)==self.post.novel,'incompatible sector and geometric calibration')
        self.tables = {'sector':prior}

    def fuse(self,identifier,width,height,native,student,detections):
        observations = [dict(r,image_id=identifier) for r in detections]
        for rows in (native,student,observations):
            for r in rows:
                validate(r,width,height)
                check(r['image_id']==identifier,'mixed images')
        check(len(student)<=100 and len(native)<=100,'unexpected raw detector output budget')
        wide = by_image(native).get(identifier,EMPTY)
        left = by_image(student).get(identifier,EMPTY)
        right = nms(by_image(observations).get(identifier,EMPTY))
        flags = view_votes(right,detections)
        boxes = combine(left,right,wide,width,height,'vote_sector',self.tables,(pairs(left,right),{}),flags)
        return coco_rows(identifier,boxes),coco_rows(identifier,right)

    def image(self,bgr,identifier,*,native,student,protected,detections):
        h,w = bgr.shape[:2]
        check(all(r['image_id']==identifier for r in protected),'student and protected inputs disagree')
        mixed,teacher = self.fuse(identifier,w,h,native,student,detections)
        return self.post.image(bgr,protected,mixed=mixed,student=student,teacher=teacher)


def run(tables,images,image_root,native,student,protected,world,output,recovery='confident',gate='bands'):
    if output.exists():
        raise FileExistsError(output)
    cv2.setNumThreads(1)
    pipeline = DetectorPair(tables,recovery,gate)
    metadata = json.loads(images.read_bytes())
    if isinstance(metadata,dict):
        metadata = metadata['images']
    index = {im['id']:im for im in metadata}
    check(len(index)==len(metadata)>0,'duplicate or empty image list')
    doc = json.loads(world.read_bytes())
    names = [x['name'] for x in sorted(json.loads((tables/'classes.json').read_bytes()),key=lambda x:x['id'])]
    verify_world(doc,metadata,names)
    sources = {}
    for key,path in [('native',native),('student',student),('protected',protected)]:
        rows = json.loads(path.read_bytes())
        sources[key] = {i:[rows[j] for j in indices] for i,indices in group_rows(rows,index).items()}
    out = []
    for i,im in index.items():
        item = doc['predictions'][im['file_name']]
        check(item['shape']==[im['height'],im['width']],'teacher shape mismatch')
        bgr = decode(image_root,im)
        # decode() checks resolution and confines the file to image_root.
        check(sha256((image_root/im['file_name']).read_bytes()).hexdigest()==item['image_sha256'],
              'teacher and student images differ')
        result = pipeline.image(bgr,i,detections=item['detections'],
                                **{k:v.get(i,[]) for k,v in sources.items()})
        out.extend(result)
    data = json.dumps(out,separators=(',',':'),allow_nan=False).encode()
    with output.open('xb') as f:
        f.write(data)
    print(json.dumps(dict(images=len(index),boxes=len(out),sha256=sha256(data).hexdigest())))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('tables','images','image-root','native','student','protected','world','output'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--gate',choices=('bands','joint'),default='bands')
    cli.add_argument('--recovery',choices=RECOVERIES,default='confident')
    run(**vars(cli.parse_args()))
