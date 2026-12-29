"""Angular center bias and tangent-rectangle extent calibration for frozen detection outputs."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


MODES = ('offset','size','flat','sphere')
# One normalized pixel spans 360/1920 degrees on an ERP. For non-ERP it is a raster unit.
PARAMS = dict(width=1920.,height=960.,max_offset=8.,max_fraction=.35,max_ratio=1.4,
              ridge=24.,delta_pos=2.,delta_extent=.06,passes=10)
PARAMS['modes'] = list(MODES)
STYLE = 'ce26682bda4661ea7ec38f220e4a5d02636215e97af2e726094743ba7b071976'


def raster(rows,w,h):
    a = np.asarray(rows)
    size = np.broadcast_to(np.stack(np.broadcast_arrays(w,h),axis=-1),(len(a),2))
    if (a.ndim!=2 or a.shape[1]!=6 or not np.isfinite(a).all() or
            not np.isfinite(size).all() or np.any(size<=0) or np.any(a[:,4:]<=a[:,2:4]) or
            np.any(a[:,1]<0) or np.any(a[:,1]>1)):
        raise ValueError('invalid original-image detections')
    return size,np.array([PARAMS['width'],PARAMS['height']])/size


def targets(rows,truth,w,h):
    _,units = raster(rows,w,h)
    if (truth.shape!=(len(rows),4) or not np.isfinite(truth).all() or np.any(truth[:,2:]<=truth[:,:2])):
        raise ValueError('invalid target extents')
    size = rows[:,4:]-rows[:,2:4]
    center = .5*((truth[:,:2]-rows[:,2:4])+(truth[:,2:]-rows[:,4:]))
    return np.column_stack((center*units,np.log((truth[:,2:]-truth[:,:2])/size)))


def perspective(mid,span,shape):
    """Extent of a tangent rectangle relative to the horizontal and vertical middle rays.

    Along each horizontal edge latitude moves toward zero as the distance from
    its midpoint grows. Its extrema therefore occur at corners or the midpoint.
    A cropped, non 2:1 raster and any singular polar patch have zero contribution.
    """
    phi = np.pi*(.5-mid[:,1]/shape[:,1])
    dx = np.pi*span[:,0]/shape[:,0]
    dy = .5*np.pi*span[:,1]/shape[:,1]
    ok = ((shape[:,0]==2*shape[:,1]) & (dx<np.pi*.49) & (np.abs(phi)+dy<np.pi*.49))
    lat = np.where(ok,phi,0.)
    dx,dy = np.where(ok,dx,.1),np.where(ok,dy,.1)
    horizontal = np.cos(lat)*np.tan(dx)
    edges = lat[:,None]+dy[:,None]*np.array([-1.,1.])
    length = np.cos(edges)/np.cos(dy[:,None])
    angle = np.arctan2(horizontal[:,None],length)
    corner = np.arctan2(np.sin(edges)/np.cos(dy[:,None]),np.hypot(length,horizontal[:,None]))
    lower = np.minimum(edges[:,0],corner[:,0])
    upper = np.maximum(edges[:,1],corner[:,1])
    tick = PARAMS['height']/np.pi
    geom = np.column_stack((np.sin(lat),1.-np.cos(lat),
        np.log(angle.max(1)/dx),np.log((upper-lower)/(2.*dy)),(lat-.5*(lower+upper))*tick))
    geom[:,2:4] = geom[:,2:4].clip(0.,.5)
    geom[:,4] = geom[:,4].clip(-12.,12.)
    geom[~ok] = 0.
    return geom


def basis(rows,w,h,mode):
    if mode not in MODES:
        raise ValueError(mode)
    dims,scale = raster(rows,w,h)
    ones = np.ones((len(rows),1))
    if mode in ('offset','size'):
        return ones
    span = rows[:,4:]-rows[:,2:4]
    u = span*scale
    center = .5*(rows[:,4:]+rows[:,2:4])
    edge = np.column_stack((rows[:,2:4],dims-rows[:,4:]))
    near = np.clip(1.-edge/np.tile(span,(1,2)),0.,1.)
    flat = np.column_stack((ones,np.log2(u/48.).clip(-4.,4.),rows[:,1],
                            (np.minimum(u.min(1),48.)-48.)/32.,near))
    if mode=='flat':
        return flat
    geom = perspective(center,span,dims)*np.array([1.,2.,10.,10.,.25])
    return np.column_stack((flat,geom))


def mix(x,weights,bank):
    coeff = np.asarray(bank,float)
    if (coeff.ndim!=3 or coeff.shape[1:]!=(x.shape[1],4) or
            weights.shape!=(len(x),len(coeff)) or not np.isfinite(weights).all() or
            np.any(weights<0.) or not np.allclose(weights.sum(1),1.,atol=1.e-9,rtol=0.)):
        raise ValueError('incompatible predictions or gate')
    return np.einsum('nc,nk,ckf->nf',weights,x,coeff)


def correct(rows,w,h,steps):
    dims,scale = raster(rows,w,h)
    if steps.shape!=(len(rows),4) or not np.isfinite(steps).all():
        raise ValueError('malformed localization values')
    span = rows[:,4:]-rows[:,2:4]
    center = .5*(rows[:,4:]+rows[:,2:4])
    limit = np.minimum(PARAMS['max_offset']/scale,PARAMS['max_fraction']*span)
    shift = (steps[:,:2]/scale).clip(-limit,limit)
    cap = np.log(PARAMS['max_ratio'])
    half = .5*span*np.exp(steps[:,2:].clip(-cap,cap))
    out = np.column_stack((np.maximum(center+shift-half,0.),np.minimum(center+shift+half,dims)))
    if np.any(out[:,2:]<=out[:,:2]):
        raise ValueError('empty corrected detection')
    return out


def load(path,expected):
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    if (sha256(raw).hexdigest()!=expected or doc['params']!=PARAMS or doc['style']!=STYLE or
            any(sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()!=v
                for k,v in doc['code'].items())):
        raise ValueError('wrong angular model or version')
    return doc
