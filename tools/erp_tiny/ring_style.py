"""Camera-style evidence from ERP latitude rings. No file names, source IDs or annotations at inference."""
import cv2
import numpy as np


# Normalized zenith and nadir distances. Dense near the poles, sparse along the equator.
LIMITS = (0.,1/512,1/128,1/32,1/8,1/4,1/2)


def rings(bgr):
    """Measure horizontal circular differences and pole-to-equator derivatives without moving pixels."""
    if bgr.ndim!=3 or bgr.dtype!=np.uint8 or bgr.shape[2]!=3 or min(bgr.shape[:2])<8:
        raise ValueError('expected a BGR panorama')
    h,w = bgr.shape[:2]
    # At most four scanlines per interval. Analyse full-width rows for invariance to longitude.
    f = np.array(LIMITS)
    r = f[:-1,None]+np.diff(f)[:,None]*np.array([.0,.25,.50,.75])
    i = (r*h).astype(int)
    pos = np.vstack([i,h-1-i])
    neighbor = np.vstack([i+1,h-2-i])
    luminance = cv2.cvtColor(bgr[np.vstack([pos,neighbor]).ravel()],cv2.COLOR_BGR2GRAY).astype(np.int16)
    a,b = np.split(luminance.reshape(-1,4,w),2)
    dx = np.abs(a-np.roll(a,1,axis=-1))
    dy = np.abs(a-b)
    mean = lambda x:x.mean(axis=(1,2))
    # Rescaled gradients preserve low-amplitude structure that would disappear after 192x96 resizing.
    x,y = np.log1p(mean(dx)),np.log1p(mean(dy))
    parts = [mean(a)/255.,a.std(axis=(1,2))/128.,mean(a<=3),mean(a>=252),x,y,x-y]
    for grad in (dx,dy):
        parts.extend((mean(grad==0),mean(grad>8),mean(grad>32)))
    return np.stack(parts,axis=1)


def design(bands,profiles,mode):
    if (bands.ndim!=3 or bands.shape[1:]!=(6,17) or profiles.shape!=(len(bands),12,13) or
            not np.isfinite(bands).all() or not np.isfinite(profiles).all() or (bands<0.).any()):
        raise ValueError('invalid image descriptors')
    b = bands.reshape(len(bands),102)
    if mode=='bands':
        return b
    if mode=='relative':
        u = np.log(bands+1/1024.)
        ratios = u[:,:,[7,9,13,15]]-u[:,:,[8,10,14,16]]
        return np.column_stack([b,ratios.reshape(len(b),24),(u-u.mean(1,keepdims=True)).reshape(len(b),102)])
    if mode=='rings':
        return profiles.reshape(len(bands),156)
    if mode=='combined':
        return np.column_stack([b,profiles.reshape(len(bands),156)])
    if mode=='equator':
        return np.column_stack([b,profiles[:,[4,5,10,11]].reshape(len(bands),52)])
    raise ValueError('unexpected appearance mode')
