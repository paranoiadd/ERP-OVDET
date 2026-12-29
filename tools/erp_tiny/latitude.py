"""Resample latitude while keeping high angular resolution near the horizon.

All maps are defined on continuous pixel edges. OpenCV samples pixel centres,
whereas COCO and the detector use edges for the box coordinates.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np


@dataclass(frozen=True)
class LatitudeMap:
    width: int
    height: int
    factor: float
    mode: str='focus'
    core: float=.36
    transition: float=.08
    ratio: float=.5625

    def __post_init__(self):
        if self.mode not in ('focus','flat','cut'):
            raise ValueError('invalid latitude profile')
        if not (0<self.core and 0<self.transition and self.core+2*self.transition<1
                and self.core+self.transition<self.ratio<=1):
            raise ValueError('non-monotone vertical warp')
        if min(self.width,self.height)<=0 or self.factor<=0:
            raise ValueError('image or magnification')

    @property
    def shape(self):
        scale=min(1333/self.width,800/self.height)*self.factor
        return (int(self.height*scale*self.ratio+.5),int(self.width*scale+.5))

    @property
    def background_density(self):
        # The falloff is a cosine on each side. Its mean density is exactly
        # halfway between the central and peripheral densities.
        middle=self.core+self.transition
        return (self.ratio-middle)/(1-middle)

    def source_y(self,target_y):
        a,b=edges(self)
        return np.interp(target_y,b,a)

    def target_y(self,source_y):
        a,b=edges(self)
        return np.interp(source_y,a,b)

    def project(self,boxes):
        out=np.asarray(boxes,dtype=np.float64).reshape(-1,4).copy()
        out[:,::2]*=self.shape[1]/self.width
        out[:,1::2]=self.target_y(out[:,1::2])
        return out

    def restore(self,boxes):
        out=np.asarray(boxes,dtype=np.float64).reshape(-1,4).copy()
        valid=np.isfinite(out).all(1)
        if self.mode=='cut':
            valid&=(out[:,1]>2)&(out[:,3]<self.shape[0]-2)
        out[:,::2]=np.clip(out[:,::2]*self.width/self.shape[1],0,self.width)
        out[:,1::2]=self.source_y(out[:,1::2])
        valid&=(out[:,2:]>out[:,:2]).all(1)
        return out,valid

    def resample(self,image):
        import cv2
        if image.shape[:2]!=(self.height,self.width):
            raise ValueError('source pixels must be the original panorama')
        mx,my=remap(self)
        return cv2.remap(image,mx,my,interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


@lru_cache(maxsize=12)
def edges(spec):
    h=spec.height
    oh=spec.shape[0]
    if spec.mode=='cut':
        offset=(1-spec.ratio)*h/2
        source=np.array([offset,h-offset],dtype=np.float64)
        dest=np.array([0,oh],dtype=np.float64)
    elif spec.mode=='flat':
        source=np.array([0,h],dtype=np.float64)
        dest=np.array([0,oh],dtype=np.float64)
    else:
        source=np.arange(h+1,dtype=np.float64)
        d=np.abs((source[:-1]+.5)/h-.5)
        phase=np.clip((d-.5*spec.core)/spec.transition,0,1)
        rho=spec.background_density
        density=rho+(1-rho)*.5*(1+np.cos(np.pi*phase))
        dest=np.r_[0.,np.cumsum(density)]
        dest*=oh/dest[-1]
        dest[-1]=float(oh)
    source.setflags(write=False)
    dest.setflags(write=False)
    return source,dest


@lru_cache(maxsize=2)
def remap(spec):
    h,w=spec.shape
    x=((np.arange(w,dtype=np.float64)+.5)*spec.width/w-.5).astype(np.float32)
    y=(spec.source_y(np.arange(h,dtype=np.float64)+.5)-.5).astype(np.float32)
    return np.meshgrid(x,y)
