"""Inference only. Calibrate post-NMS COCO predictions using a single BGR panorama and frozen tables."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

try:
    from .annotation_geometry import RULES, parameters
    from .edge_infer import SOURCES, correct as relative_box, group
    from .edge_router import cue, load as load_scene
    from .ray_model import MODES, STYLE, basis, correct, mix
    from .scene_style import TYPES, descriptor, features, normalize
except ImportError:
    from annotation_geometry import RULES, parameters
    from edge_infer import SOURCES, correct as relative_box, group
    from edge_router import cue, load as load_scene
    from ray_model import MODES, STYLE, basis, correct, mix
    from scene_style import TYPES, descriptor, features, normalize


RAY = '8d81a1e7ff7794a175f79e7317c7a4190353fbdb17f36b698d67e247fc786706'
METHODS = ('relative',*MODES,'small_center')


def checked(path,expected):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError('calibration table mismatch: '+str(path))
    return json.loads(data)


def validate(r,w,h):
    c,score,box = r['category_id'],r['score'],r['bbox']
    if (c not in range(1,72) or not 0.<=score<=1. or len(box)!=4 or not all(map(isfinite,box)) or
            min(box[2:])<=0. or min(box[:2])<-.001 or box[0]+box[2]>w+.001 or box[1]+box[3]>h+.001):
        raise ValueError('expected native-pixel xywh and one-based categories')


class Calibrator:
    """Use one Calibrator instance across a stream. Supply detections from one image per call."""
    def __init__(self,tables,mode='relative',gate='joint',coefficients='teacher',score_source='auto'):
        if mode not in METHODS or gate not in TYPES or coefficients not in RULES or (
                mode=='relative' and coefficients not in ('teacher','own')):
            raise ValueError('unknown calibration option')
        if score_source not in ('auto','detector','output'):
            raise ValueError('unknown calibration score source')
        # Relative edge regressions were evaluated on raw parent features. The angular
        # regression sees the post-ranking output at the point it is applied.
        self.use_output = score_source=='output' or (score_source=='auto' and mode!='relative')
        self.mode,self.gate,self.coefficients = mode,gate,coefficients
        self.scene = load_scene(Path(tables)/'edge_scene.json')
        self.style = checked(Path(tables)/'scene_style.json',STYLE)
        self.ray = checked(Path(tables)/'ray_model.json',RAY) if mode!='relative' else None
        self.novel = set(self.scene['novel'])

    def probabilities(self,bands,parents,role):
        key = role+'_joint' if self.gate=='joint' else self.gate
        params = self.style['models'][key]
        z = cue(parents,self.scene['base'],self.scene['params']['cue_floor'])
        x = features(bands[None],np.asarray([z]),self.gate)
        v,_,_ = normalize(x,np.asarray(params['center']),np.asarray(params['scale']))
        logits = np.r_[1.,v[0]]@np.asarray(params['weights'])
        p = np.exp(logits-logits.max())
        return p/p.sum()

    def revise(self,role,probability,objects,w,h):
        expert = role if self.coefficients=='own' else 'teacher'
        if self.mode=='relative':
            bank = self.scene['models'][expert]['known']
            weights = np.stack([bank[k] for k in self.scene['domains']])
            ratios = np.tensordot(probability,weights,axes=1).tolist()
            return [relative_box(r['bbox'],r['score'],w,h,ratios) for r in objects]
        det = np.array([[r['category_id'],r['score'],*r['bbox']] for r in objects],dtype=float)
        det[:,4:] += det[:,2:4]
        mix_weights = np.broadcast_to(probability,(len(objects),len(probability)))
        def steps(mode):
            coeff = parameters(self.ray,role,mode,self.coefficients)
            return mix(basis(det,w,h,mode),mix_weights,coeff)
        if self.mode=='small_center':
            short = np.minimum((det[:,4]-det[:,2])*1920./w,(det[:,5]-det[:,3])*960./h)
            gate = ((48.-short)/24.).clip(0.,1.)[:,None]
            adjusted = gate*steps('offset')+(1.-gate)*steps('sphere')
        else:
            adjusted = steps(self.mode)
        boxes = correct(det,w,h,adjusted)
        boxes[:,2:] -= boxes[:,:2]
        return boxes.tolist()

    def image(self,bgr,rows,*,origin='student',sources=None,appearance=None):
        """For fused inputs, sources maps a role to the corresponding raw detections."""
        if (len(rows)>100 or origin not in SOURCES or
                (sources is not None and (not sources or not set(sources)<=set(SOURCES)))):
            raise ValueError('expected one panorama with up to 100 output detections')
        if not rows:
            return []
        h,w = bgr.shape[:2]
        if bgr.ndim!=3 or bgr.shape[2]!=3 or bgr.dtype!=np.uint8:
            raise ValueError('expected BGR uint8')
        parents = {origin:rows} if sources is None else sources
        i = rows[0]['image_id']
        for batch in [rows,*parents.values()]:
            for r in batch:
                validate(r,w,h)
                if r['image_id']!=i:
                    raise ValueError('mixed images')
        by_class = group(parents,self.novel) if sources is not None else None
        chosen = defaultdict(list)
        out = [r.copy() for r in rows]
        for j,row in enumerate(rows):
            c = row['category_id']
            if c not in self.novel:
                continue
            if sources is None:
                chosen[origin].append((j,row))
            else:
                match = [(k,q) for k,q in by_class[i,c]
                         if max(abs(a-b) for a,b in zip(q['bbox'],row['bbox']))<1.e-7]
                if len(match)!=1:
                    raise ValueError('cannot recover a unique pre-reranking source')
                role,parent = match[0]
                chosen[role].append((j,row if self.use_output else parent))
        if not chosen:
            return out
        bands = descriptor(bgr) if appearance is None else appearance
        for role,items in chosen.items():
            p = self.probabilities(bands,parents[role],role)
            index,original = zip(*items)
            revised = self.revise(role,p,original,w,h)
            for j,box in zip(index,revised):
                out[j]['bbox'] = box
        return out


def decode(root,im):
    root = Path(root).resolve()
    source = (root/im['file_name']).resolve()
    if root not in source.parents:
        raise ValueError('image must be under image-root')
    image = cv2.imdecode(np.frombuffer(source.read_bytes(),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape[:2]!=(im['height'],im['width']):
        raise ValueError('image does not match metadata')
    return image


def group_rows(rows,index):
    selected = defaultdict(list)
    for j,row in enumerate(rows):
        i = row['image_id']
        if i not in index:
            raise ValueError('unknown image')
        selected[i].append(j)
    return selected


def run(tables,images,image_root,predictions,output,origin,student,teacher,mode,gate,coefficients,score_source='auto'):
    if output.exists():
        raise FileExistsError(output)
    cv2.setNumThreads(1)
    predictor = Calibrator(tables,mode,gate,coefficients,score_source)
    images = json.loads(images.read_bytes())
    if isinstance(images,dict):
        images = images['images']
    index = {im['id']:im for im in images}
    if len(index)!=len(images):
        raise ValueError('duplicate image identifiers')
    rows = json.loads(predictions.read_bytes())
    lookup = group_rows(rows,index)
    grouped = {}
    for k,f in (('student',student),('teacher',teacher)):
        if f is not None:
            raw = json.loads(f.read_bytes())
            grouped[k] = {i:[raw[j] for j in loc] for i,loc in group_rows(raw,index).items()}
    out = list(rows)
    begin = perf_counter()
    decode_s = 0.
    for i,indices in lookup.items():
        sources = {k:by_image.get(i,[]) for k,by_image in grouped.items()} or None
        start = perf_counter()
        bgr = decode(image_root,index[i])
        decode_s += perf_counter()-start
        found = predictor.image(bgr,[rows[j] for j in indices],origin=origin,sources=sources)
        for j,row in zip(indices,found):
            out[j] = row
    elapsed = perf_counter()-begin
    raw = json.dumps(out,separators=(',',':'),allow_nan=False).encode()
    with output.open('xb') as f:
        f.write(raw)
    print(json.dumps(dict(images=len(lookup),predictions=len(out),seconds=elapsed,
                          decode_s=decode_s,sha256=sha256(raw).hexdigest())))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    for p in ('tables','images','image-root','predictions','output'):
        cli.add_argument('--'+p,required=True,type=Path)
    cli.add_argument('--origin',choices=SOURCES,default='student')
    cli.add_argument('--student',type=Path)
    cli.add_argument('--teacher',type=Path)
    cli.add_argument('--mode',choices=METHODS,default='relative')
    cli.add_argument('--gate',choices=TYPES,default='joint')
    cli.add_argument('--coefficients',choices=RULES,default='teacher')
    cli.add_argument('--score-source',choices=('auto','output','detector'),default='auto')
    run(**vars(cli.parse_args()))
