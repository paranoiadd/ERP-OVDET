"""Optional full-width colour and texture descriptors for conditional box regression."""
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np


BANDS = 6
TYPES = ('global','bands','joint')
SIZE = (192,96)
MIN_STD = .015
PARAMS = dict(bands=BANDS,width=SIZE[0],height=SIZE[1],floor=MIN_STD,base_scale=4.)


def signals(bgr):
    """No source metadata, absolute size or yaw in the descriptor. The colour channels use OpenCV BGR order."""
    if bgr.dtype!=np.uint8 or bgr.ndim!=3 or bgr.shape[2]!=3 or min(bgr.shape[:2])<2:
        raise ValueError('expected an 8-bit colour image')
    image = cv2.resize(bgr,SIZE,interpolation=cv2.INTER_AREA).astype(np.float64)/255.
    light = image@np.array([.114,.587,.299])
    contrast = image.max(2)-image.min(2)
    dx = np.abs(light-np.roll(light,1,axis=1))
    dy = np.abs(np.diff(light,axis=0,prepend=light[:1]))
    return np.dstack((image,image*image,contrast,dx,dy,dx*dx,dy*dy,light<.1,light>.9,
                      dx>.05,dy>.05,dx>.2,dy>.2))


def descriptor(bgr):
    values = signals(bgr)
    return values.reshape(BANDS,-1,values.shape[2]).mean(1)


def features(bands,cues,mode):
    if (mode not in TYPES or bands.ndim!=3 or bands.shape[1:]!=(BANDS,17) or
            not np.isfinite(bands).all() or not np.isfinite(cues).all() or cues.shape!=(len(bands),50)):
        raise ValueError('incompatible visual or Base context')
    if mode=='global':
        return bands.mean(1)
    values = bands.reshape(len(bands),-1)
    return np.column_stack((values,cues*PARAMS['base_scale'])) if mode=='joint' else values


def normalize(z,center=None,spread=None):
    if center is None:
        center,spread = z.mean(0),z.std(0).clip(MIN_STD,None)
    return ((z-center)/spread).clip(-6.,6.),center,spread


def load_model(path,expected):
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    if (sha256(raw).hexdigest()!=expected or doc['params']!=PARAMS or
            any(sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()!=v for k,v in doc['code'].items())):
        raise ValueError('scene appearance model changed')
    return doc
