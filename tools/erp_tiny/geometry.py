"""ERP horizontal context windows. No annotation is needed to position a test view."""
from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass(frozen=True)
class Window:
    # Coordinates in original image pixels. Only x may extend outside the ERP.
    x:int
    y:int
    width:int
    height:int
    image_width:int
    image_height:int
    cyclic:bool

    def __post_init__(self):
        if not (0<self.width<=self.image_width and 0<self.height<=self.image_height
                and 0<=self.y<=self.image_height-self.height):
            raise ValueError('invalid dimensions')
        if self.cyclic and self.image_width!=2*self.image_height:
            raise ValueError('horizontal wrap requires a full 2:1 ERP')
        if not self.cyclic and not 0<=self.x<=self.image_width-self.width:
            raise ValueError('non-panoramic crop outside frame')

    @property
    def edges(self):
        return (self.x!=0,self.y!=0,self.x+self.width!=self.image_width,self.y+self.height!=self.image_height)

    def extract(self,image):
        if image.shape[:2]!=(self.image_height,self.image_width):
            raise ValueError('window and decoded image disagree')
        stripe=image[self.y:self.y+self.height]
        if self.x>=0 and self.x+self.width<=self.image_width:
            return stripe[:,self.x:self.x+self.width].copy()
        return np.take(stripe,np.arange(self.x,self.x+self.width)%self.image_width,axis=1)

    def project(self,boxes):
        """Map xyxy boxes into the crop, including the context wrapped from the other side."""
        a=np.asarray(boxes,dtype=np.float32).reshape(-1,4).copy()
        if self.cyclic:
            center=(a[:,0]+a[:,2])/2
            shift=np.floor((self.x+self.width/2-center)/self.image_width+.5)*self.image_width
            a[:,[0,2]]+=shift[:,None]
        a-=np.array([self.x,self.y,self.x,self.y],np.float32)
        area=np.prod(np.maximum(0,a[:,2:]-a[:,:2]),axis=1)
        a=np.clip(a,0,np.array([self.width,self.height]*2,np.float32))
        visible=np.prod(np.maximum(0,a[:,2:]-a[:,:2]),axis=1)/np.maximum(1e-8,area)
        return a,visible

    def restore(self,boxes,margin=2,allow_context=False,min_visible=None):
        """Map local xyxy to ordinary COCO coordinates. A wrapped box can never span the whole frame."""
        a=np.asarray(boxes,dtype=np.float32).reshape(-1,4).copy()
        valid=np.isfinite(a).all(1)&((a[:,2:]-a[:,:2])>0).all(1)
        for i,(used,side) in enumerate(zip(self.edges,[0,0,self.width,self.height])):
            if used:
                valid&=(a[:,i]>margin) if i<2 else (a[:,i]<side-margin)
        a+=np.array([self.x,self.y,self.x,self.y],np.float32)
        center=(a[:,0]+a[:,2])/2
        if allow_context and self.cyclic:
            a[:,[0,2]]-=np.floor(center/self.image_width)[:,None]*self.image_width
        else:
            valid&=(center>=0)&(center<self.image_width)
        # Preserve ordinary released boxes ending exactly at the original image boundary.
        # Reject true seam crossings which cannot be a single rectangle in this evaluator.
        if min_visible is not None and not .5<min_visible<=1:
            raise ValueError('a unique majority must be visible')
        if self.cyclic and min_visible is not None:
            # Keep only the dominant contiguous part of a boundary prediction.
            # The center stays on the same side and no second fragment is emitted.
            visible=np.minimum(a[:,2],self.image_width)-np.maximum(a[:,0],0)
            valid&=visible>=min_visible*np.maximum(a[:,2]-a[:,0],1e-6)
        else:
            valid&=(a[:,0]>=-max(margin,1))&(a[:,2]<=self.image_width+max(margin,1))
        a=np.clip(a,0,np.array([self.image_width,self.image_height]*2,np.float32))
        valid&=((a[:,2:]-a[:,:2])>0).all(1)
        return a,valid


def windows(width,height,zoom,cyclic=True,band=.45,offset=0.):
    if zoom not in (2,3,4) or not 0<band<=1 or abs(offset)>.5:
        raise ValueError('unsupported zoom, latitude band or phase')
    n=zoom+1
    w,h=round(width/zoom),round(height*band)
    wrap=bool(cyclic and width==2*height)
    y=(height-h)//2
    result=[]
    for j in range(n):
        if wrap:
            cx=(j+.5+offset)*width/n
            x=round(cx-w/2)
        else:
            x=round(j*(width-w)/(n-1))
        result.append(Window(x,y,w,h,width,height,wrap))
    return result


def canonical_short(xyxy,w,h):
    f=min(1333/w,800/h)
    size=np.asarray(xyxy).reshape(-1,4)
    return np.min((size[:,2:]-size[:,:2])*[int(w*f+.5)/w,int(h*f+.5)/h],axis=1)
