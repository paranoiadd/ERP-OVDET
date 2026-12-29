"""Category-free edge profiles in native pixels. Appearance is sampled before reducing the resolution."""
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np


SAMPLES = 40
MARGIN = 12
WIDTH = SAMPLES+2*MARGIN
RADIUS = 9
AXIS = (np.arange(WIDTH,dtype=np.float32)+.5-MARGIN)/SAMPLES
DIMS = 7
CHANNELS = 9
DIM = CHANNELS*(2*RADIUS+1)+DIMS
SIGNS = np.array([1.,1.,-1.,-1.])
PARAMS = dict(positions=SAMPLES,margin=MARGIN,radius=RADIUS,context=DIMS,
              channels=CHANNELS,max_step=.18,seed=3407,offset_noise=.12,logsize_noise=.15)


def validate(boxes,w,h):
    if (w<=1 or h<=1 or boxes.ndim!=2 or boxes.shape[1]!=4 or not np.isfinite(boxes).all()
            or (boxes[:,2:]<=boxes[:,:2]).any() or (boxes[:,:2]<-.01).any()
            or (boxes[:,2:]>np.asarray([w,h])+.01).any()):
        raise ValueError('expected finite in-frame xyxy boxes')


def perturb(truth,w,h,rng):
    """Generate independent centers and scales without conditioning on a detector or a class."""
    validate(truth,w,h)
    size = truth[:,2:]-truth[:,:2]
    center = .5*(truth[:,:2]+truth[:,2:])
    offset = size*PARAMS['offset_noise']*rng.normal(size=size.shape).clip(-1.5,1.5)
    half = .5*size*np.exp(PARAMS['logsize_noise']*rng.normal(size=size.shape).clip(-1.5,1.5))
    out = np.column_stack((np.maximum(center+offset-half,0.),np.minimum(center+offset+half,(w,h))))
    validate(out,w,h)
    return out


def strides(boxes):
    return np.tile(boxes[:,2:]-boxes[:,:2],(1,2))


def target(boxes,truth):
    return (truth-boxes)*SIGNS/strides(boxes)


def modify(boxes,step,w,h,gain=1.):
    if (step.shape!=boxes.shape or not np.isfinite(step).all()
            or not np.isfinite(gain) or abs(gain)>1.):
        raise ValueError('invalid edge response')
    displacement = step.clip(-PARAMS['max_step'],PARAMS['max_step'])
    out = boxes+gain*displacement*SIGNS*strides(boxes)
    out = np.clip(out,0.,np.tile(np.array([w,h]).T,(1,2)) if np.ndim(w) else [w,h,w,h])
    if (out[:,2:]<=out[:,:2]).any():
        raise ValueError('collapsed correction')
    return out


def patches(bgr,boxes):
    h,w = bgr.shape[:2]
    validate(boxes,w,h)
    if bgr.shape!=(h,w,3) or bgr.dtype!=np.uint8 or not 0<len(boxes)<=256:
        raise ValueError('invalid image or batch')
    lo = boxes[:,:2].astype(np.float32)
    span = (boxes[:,2:]-boxes[:,:2]).astype(np.float32)
    pos = lo[:,:,None]+span[:,:,None]*AXIS[None,None,:]
    x = pos[:,0]-.5
    if w==2*h:
        # A one-pixel extension also wraps bilinear contributions at the exact seam.
        # Use a patch-local index and concatenate only the two boundary columns once per image.
        x = np.remainder(pos[:,0],w)+.5
        bgr = cv2.copyMakeBorder(bgr,0,0,1,1,cv2.BORDER_WRAP)
    y = pos[:,1]-.5
    xx = np.repeat(x[:,None,:],WIDTH,axis=1).reshape(-1,WIDTH)
    yy = np.repeat(y[:,:,None],WIDTH,axis=2).reshape(-1,WIDTH)
    values = cv2.remap(bgr,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return values.reshape(-1,WIDTH,WIDTH,3)


def profile(strip):
    """For each edge, sample contrast, consistency and support along its inward normal."""
    cut = slice(MARGIN-RADIUS,MARGIN+RADIUS+1)
    strip = strip[:,MARGIN+2:WIDTH-MARGIN-2,:MARGIN+RADIUS+3,:].astype(np.float32)*(1./255.)
    edge = strip[:,:,cut]-strip[:,:,MARGIN-RADIUS-1:MARGIN+RADIUS]
    long = strip[:,:,MARGIN-RADIUS+2:MARGIN+RADIUS+3]-strip[:,:,MARGIN-RADIUS-3:MARGIN+RADIUS-2]
    strength = np.abs(edge).mean(3)
    far = np.abs(long).mean(3)
    tangential = np.abs(np.diff(strip[:,:,cut],axis=1)).mean((1,3))
    cols = (strength.mean(1),np.abs(edge.mean(1)).mean(2),strength.std(1),
            (strength>.05).mean(1),far.mean(1),np.abs(long.mean(1)).mean(2),
            (far>.1).mean(1),tangential,strength[:,9:-9].mean(1))
    return np.stack(cols,axis=2).reshape(len(strip),-1).astype(np.float32)


def context(boxes,w,h):
    size = strides(boxes)
    side = size*np.array([1920./w,960./h,1920./w,960./h])
    gap = np.column_stack((boxes[:,:2],np.array([w,h])-boxes[:,2:]))
    vertical = np.tile([0.,1.,0.,1.],(len(boxes),1))
    phi = (np.pi*(.5-(boxes[:,1]+boxes[:,3])/(2.*h))) if w==2*h else np.zeros(len(boxes))
    lat = np.broadcast_to(phi[:,None],size.shape)
    return np.stack((np.log2(side/32.).clip(-5.,5.),np.log2(side[:,[1,0,3,2]]/32.).clip(-5.,5.),
       np.clip(1.-gap/size,0.,1.),vertical,1.-np.cos(lat),vertical*np.sin(lat)*SIGNS,
       np.full_like(size,float(w==2*h))),axis=2).astype(np.float32)


def describe(bgr,boxes):
    if not len(boxes):
        return np.empty((0,4,DIM),np.float32)
    chunks = []
    for start in range(0,len(boxes),192):
        current = boxes[start:start+192]
        raw = patches(bgr,current)
        transposed = raw.transpose(0,2,1,3)
        sides = (raw,transposed,raw[:,:,::-1],transposed[:,:,::-1])
        v = np.stack([profile(s) for s in sides],axis=1)
        chunks.append(np.concatenate((context(current,bgr.shape[1],bgr.shape[0]),v),axis=2))
    out = np.concatenate(chunks)
    if out.shape!=(len(boxes),4,DIM) or not np.isfinite(out).all():
        raise ValueError('invalid appearance')
    return out


def predict(x,model):
    z = x.reshape(-1,DIM)[:,:model['inputs']]
    z = ((z-np.array(model['center'],np.float32))/np.array(model['std'],np.float32)).clip(-6.,6.)
    for j,(weight,bias) in enumerate(model['layers']):
        z = z@np.asarray(weight,np.float32).T+np.asarray(bias,np.float32)
        if j<len(model['layers'])-1:
            z = np.maximum(z,0.)
    return (z[:,0]/10.).reshape(-1,4).astype(float)


def load(path,expected):
    raw = Path(path).read_bytes()
    obj = json.loads(raw)
    if (sha256(raw).hexdigest()!=expected or obj['params']!=PARAMS or
            obj['code']['contour.py']!=sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError('unmatched edge profiles')
    return obj
