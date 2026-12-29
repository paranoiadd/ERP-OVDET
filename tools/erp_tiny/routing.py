"""Choose a fixed number of ERP views from an already completed global pass."""
from itertools import combinations
import numpy as np

try:
    from .geometry import canonical_short, windows
except ImportError:
    from geometry import canonical_short, windows


def static_pair(image_id):
    """Evenly spaced views, with a deterministic phase independent of annotations."""
    phase=((int(image_id)*2654435761)&0xffffffff)>>31
    return (phase,phase+2)


def choose(image_id,width,height,global_rows,proposals,mode):
    """Return two of four windows. No class name, label or GT enters the decision."""
    fixed=static_pair(image_id)
    if mode=='all':
        return (0,1,2,3)
    if mode=='fixed':
        return fixed
    if mode=='rpn':
        a=np.asarray(proposals,dtype=np.float64).reshape(-1,5)
        boxes,scores=a[:,:4],a[:,4]
    elif mode=='detections':
        a=np.asarray(global_rows,dtype=np.float64).reshape(-1,6)
        boxes,scores=a[:,2:],a[:,1]
    else:
        raise KeyError(mode)
    # A low-scoring proposal can still provide a useful location. Keep the
    # largest vote per coarse cell so busy textured regions do not dominate.
    sizes=canonical_short(boxes,width,height)
    long_side=(boxes[:,2:]-boxes[:,:2]).max(1)*min(1333/width,800/height)
    remain=(sizes>=3)&(sizes<48)&(long_side<160)&(scores>.001)&np.isfinite(boxes).all(1)
    if not remain.any():
        return fixed
    mid=(boxes[remain,:2]+boxes[remain,2:])/2
    weights=np.sqrt(scores[remain])*np.clip((56-sizes[remain])/32,.25,1)
    scale=min(1333/width,800/height)
    bins=np.floor(mid*scale/24).astype(np.int64)
    _,cells=np.unique(bins,axis=0,return_inverse=True)
    cells=cells.ravel()
    vote=np.zeros((4,int(cells.max())+1),dtype=np.float64)
    for j,v in enumerate(windows(width,height,3)):
        # No credit for restored predictions whose centers fall outside the
        # original image, or for boxes close to an artificial view edge.
        x=(mid[:,0]-v.x)/v.width
        y=(mid[:,1]-v.y)/v.height
        centrality=np.clip(np.minimum(np.minimum(x,1-x),np.minimum(y,1-y))/.1,0,1)
        np.maximum.at(vote[j],cells,weights*centrality)
    combos=[fixed]+[c for c in combinations(range(4),2) if c!=fixed]
    return max(combos,key=lambda pair:float(np.maximum(vote[pair[0]],vote[pair[1]]).sum()))
