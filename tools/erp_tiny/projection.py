"""Five equatorial views with matched pixel budgets and an analytic inverse."""
from dataclasses import dataclass
import math

import numpy as np

try:
    from .size_policy import choose_size
except ImportError:
    from size_policy import choose_size


VIEWS, WIDTH, HEIGHT = 5, 1024, 704
MODES = ('flat', 'cylinder', 'footprint', 'perspective')
PROFILES = {'combo_proj_'+mode:mode for mode in MODES}


def choose_projection(w,h):
    # Only treat a 2:1 image as covering the sphere. Use the same low/high
    # endpoints and dimensions as combo_mid2 for the other validation images.
    choice=choose_size(w,h,'triple')
    if choice in ('native','triple'):
        return choice
    return 'projected' if w==2*h else 'double'


@dataclass(frozen=True)
class Camera:
    panorama_width: int
    panorama_height: int
    mode: str

    def __post_init__(self):
        if self.mode not in MODES or self.panorama_width!=2*self.panorama_height or self.panorama_height<=0:
            raise ValueError('requires a 2:1 frame and a supported projection')

    def angles(self,x,y):
        """Map pixel edges to longitude relative to the view center and downward latitude."""
        u = np.asarray(x)*2/WIDTH-1
        v = (np.asarray(y)*2-HEIGHT)/WIDTH
        yaw = np.arctan(u) if self.mode=='perspective' else u*(np.pi/4)
        if self.mode=='flat':
            pitch = v*(WIDTH/HEIGHT)*math.atan(HEIGHT/WIDTH)
        elif self.mode=='cylinder':
            pitch = np.arctan(v)
        else:
            # Both these modes have the same spherical footprint. Only the
            # horizontal allocation of samples differs at a given longitude.
            pitch = np.arctan(v*np.cos(yaw))
        return yaw,pitch

    def sampling_grid(self):
        """Grid for align_corners=False, including one circular halo column per edge."""
        x=np.arange(WIDTH,dtype=np.float64)[None,:]+.5
        y=np.arange(HEIGHT,dtype=np.float64)[:,None]+.5
        yaw,pitch=self.angles(x,y)
        grid=np.empty((VIEWS,HEIGHT,WIDTH,2),dtype=np.float32)
        w=self.panorama_width
        for view in range(VIEWS):
            longitude=((view+.5)/VIEWS+yaw/(2*np.pi))%1.
            grid[view,:,:,0]=(2*(longitude*w+1)/(w+2))-1
            grid[view,:,:,1]=2*pitch/np.pi
        return grid

    def restore(self,xyxy,view,margin=2.):
        """Axis-aligned envelope in unwrapped original pixels; one center-owner per view."""
        if not 0<=view<VIEWS or not 0<=margin<HEIGHT/2:
            raise ValueError('invalid window')
        boxes=np.asarray(xyxy,dtype=np.float64).reshape(-1,4)
        valid=np.isfinite(boxes).all(1)&(boxes[:,2:]>boxes[:,:2]).all(1)
        valid&=(boxes[:,:2]>margin).all(1)&(boxes[:,2:]<np.array([WIDTH,HEIGHT])-margin).all(1)
        x0,y0,x1,y1=boxes.T
        # Latitude extrema may lie along the top/bottom at the principal
        # meridian, even when that meridian passes through neither corner.
        xs=np.stack((x0,x1,np.clip(WIDTH/2,x0,x1)),axis=1)
        yaw,top=self.angles(xs,y0[:,None])
        _,bottom=self.angles(xs,y1[:,None])
        center=(view+.5)/VIEWS
        x=(center+yaw[:,:2]/(2*np.pi))*self.panorama_width
        y=(.5+np.stack((top.min(1),bottom.max(1)),axis=1)/np.pi)*self.panorama_height
        result=np.stack((x[:,0],y[:,0],x[:,1],y[:,1]),axis=1)
        # The 90-degree input supplies context on each side of a 72-degree output.
        mid=x.mean(1)/self.panorama_width
        valid&=(mid>=view/VIEWS)&(mid<(view+1)/VIEWS)
        # A box crossing the original seam cannot be represented by one COCO rectangle.
        valid&=(result[:,0]>=0)&(result[:,2]<=self.panorama_width)
        return result.astype(np.float32),valid
