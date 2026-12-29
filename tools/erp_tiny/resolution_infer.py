"""Inference after detector exports. No annotation file, dataset identity or GPU is required."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

try:
    from .panorama_calibrate import Calibrator, decode, descriptor, group_rows, validate
    from .scale_complement import CASES, combine as add_scale
    from .teacher_resolution import POLICY, combine as recover
    from .teacher_confidence import MODES as RECOVERY, recover_selectively
    from .scale_guard import CASES as GUARDED, guarded_scale
    from .scale_confidence import CASES as POOLING, evaluate as pool
except ImportError:
    from panorama_calibrate import Calibrator, decode, descriptor, group_rows, validate
    from scale_complement import CASES, combine as add_scale
    from teacher_resolution import POLICY, combine as recover
    from teacher_confidence import MODES as RECOVERY, recover_selectively
    from scale_guard import CASES as GUARDED, guarded_scale
    from scale_confidence import CASES as POOLING, evaluate as pool


SCALES = (*CASES,*GUARDED,*POOLING[1:])
RECOVERIES = ('standard',*RECOVERY)


def to_array(rows,novel):
    positions = [j for j,r in enumerate(rows) if r['category_id'] in novel]
    a = np.asarray([[rows[j]['category_id'],rows[j]['score'],*rows[j]['bbox']]
                    for j in positions],float).reshape(-1,6)
    a[:,4:] += a[:,2:4]
    return positions,a


def replace(rows,positions,old,new,novel):
    if old.shape!=new.shape or len(old)!=len(positions) or any(c not in novel for c in new[:,0]):
        raise ValueError('expected a fixed number of Novel slots')
    out = list(rows)
    for j,a,b in zip(positions,old,new):
        if np.array_equal(a,b):
            continue
        # Never inherit a detector-specific mask or embedding from a displaced box.
        box = rows[j]['bbox'] if np.array_equal(a[2:],b[2:]) else [
            float(b[2]),float(b[3]),float(b[4]-b[2]),float(b[5]-b[3])]
        out[j] = dict(image_id=rows[j]['image_id'],category_id=int(b[0]),score=float(b[1]),bbox=box)
    return out


def sources(mixed,positions,student,teacher):
    index = defaultdict(list)
    for is_teacher,batch in ((False,student),(True,teacher)):
        for r in batch:
            index[r['image_id'],r['category_id']].append((is_teacher,r))
    flags,raw = [],[]
    for j in positions:
        r = mixed[j]
        found = [(tag,b['score']) for tag,b in index[r['image_id'],r['category_id']]
                 if max(abs(p-q) for p,q in zip(r['bbox'],b['bbox']))<1.e-7]
        if len(found)!=1:
            raise ValueError('each mixed box must match exactly one original detection')
        flags.append(found[0][0])
        raw.append(found[0][1])
    return np.asarray(flags,bool),np.asarray(raw,float)


class ResolutionPredictor:
    """One instance can process successive unannotated panoramas. A missing stream is None."""
    def __init__(self,tables,gate='bands',scale='boxes',policy='agree',recovery='standard'):
        if (gate not in ('bands','joint') or scale not in SCALES or policy not in POLICY or
                recovery not in RECOVERIES or (recovery!='standard' and policy!='agree')):
            raise ValueError('unsupported resolution option')
        self.cal = Calibrator(tables,'sphere',gate,'projected')
        self.novel = self.cal.novel
        self.scale,self.policy,self.recovery = scale,policy,recovery
        self.detail = self.cal if gate=='bands' else Calibrator(tables,'sphere','bands','projected')

    def image(self,bgr,protected,*,extra=None,mixed=None,student=None,teacher=None):
        if (mixed is None)!=(student is None) or (mixed is None)!=(teacher is None):
            raise ValueError('mixed, student and teacher must be provided together')
        if mixed is None and self.recovery!='standard':
            raise ValueError('selective recovery requires all mixed inputs')
        if bgr.ndim!=3 or bgr.shape[2]!=3 or bgr.dtype!=np.uint8:
            raise ValueError('expected BGR uint8')
        h,w = bgr.shape[:2]
        ids = set()
        for stream in (protected,mixed,student,teacher,extra):
            if stream is None:
                continue
            for row in stream:
                validate(row,w,h)
                ids.add(row['image_id'])
        if len(ids)>1:
            raise ValueError('mixed image identifiers')
        if any(r['category_id'] not in self.novel for r in extra or []):
            raise ValueError('extra rows must contain Novel detections only')
        appearance = descriptor(bgr)
        current = self.cal.image(bgr,protected,appearance=appearance)
        if extra is not None:
            other = []
            for start in range(0,len(extra),100):
                other.extend(self.detail.image(bgr,extra[start:start+100],appearance=appearance))
            positions,old = to_array(current,self.novel)
            _,support = to_array(other,self.novel)
            i = next(iter(ids),0)
            if self.scale in GUARDED:
                merged,_ = guarded_scale(old,support,w,h,self.scale,i)
            elif self.scale in POOLING:
                choices,_ = pool(old,support,w,h,i)
                merged = choices[self.scale]
            else:
                merged,_ = add_scale(old,support,w,h,self.scale,i)
            current = replace(current,positions,old,merged,self.novel)
        if mixed is None:
            return current
        calibrated = self.cal.image(bgr,mixed,sources={'student':student,'teacher':teacher},
                                    appearance=appearance)
        positions,old = to_array(calibrated,self.novel)
        _,revised = to_array(current,self.novel)
        flags,raw = sources(mixed,positions,student,teacher)
        if self.recovery=='standard':
            result,_ = recover(old,revised,flags,raw,w,h,self.policy)
        else:
            result,_ = recover_selectively(old,revised,flags,raw,w,h,self.recovery)
        return replace(calibrated,positions,old,result,self.novel)


def run(tables,images,image_root,protected,output,*,extra=None,mixed=None,student=None,teacher=None,
        gate='bands',scale='boxes',policy='agree',recovery='standard'):
    if recovery!='standard' and mixed is None:
        raise ValueError('selective recovery requires all mixed inputs')
    if output.exists():
        raise FileExistsError(output)
    if (mixed is None)!=(student is None) or (mixed is None)!=(teacher is None):
        raise ValueError('mixed, student and teacher must be provided together')
    cv2.setNumThreads(1)
    model = ResolutionPredictor(tables,gate,scale,policy,recovery)
    meta = json.loads(images.read_bytes())
    if isinstance(meta,dict):
        meta = meta['images']
    index = {im['id']:im for im in meta}
    if len(index)!=len(meta):
        raise ValueError('duplicate images')
    data = {}
    for key,path in dict(protected=protected,extra=extra,mixed=mixed,student=student,teacher=teacher).items():
        if path is not None:
            rows = json.loads(path.read_bytes())
            ids = group_rows(rows,index)
            data[key] = {i:[rows[k] for k in loc] for i,loc in ids.items()}
            if key==('mixed' if mixed is not None else 'protected'):
                targets,out = ids,list(rows)
    begin = perf_counter()
    decode_s = 0.
    for i,indices in targets.items():
        start = perf_counter()
        bgr = decode(image_root,index[i])
        decode_s += perf_counter()-start
        result = model.image(bgr,**{key:stream.get(i,[]) for key,stream in data.items()})
        if len(result)!=len(indices):
            raise ValueError('unexpected output count')
        for j,row in zip(indices,result):
            out[j] = row
    elapsed = perf_counter()-begin
    raw = json.dumps(out,separators=(',',':'),allow_nan=False).encode()
    with output.open('xb') as f:
        f.write(raw)
    print(json.dumps(dict(images=len(targets),predictions=len(out),seconds=elapsed,
                          decode_s=decode_s,sha256=sha256(raw).hexdigest())))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('tables','images','image-root','protected','output'):
        cli.add_argument('--'+key,type=Path,required=True)
    for key in ('extra','mixed','student','teacher'):
        cli.add_argument('--'+key,type=Path)
    cli.add_argument('--gate',choices=['bands','joint'],default='bands')
    cli.add_argument('--scale',choices=SCALES,default='boxes')
    cli.add_argument('--policy',choices=list(POLICY),default='agree')
    cli.add_argument('--recovery',choices=RECOVERIES,default='standard')
    run(**vars(cli.parse_args()))
