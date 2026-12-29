"""Sample proposals into CLIP's input frame. All coordinates use original image pixels."""
from hashlib import sha256
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT/'checkpoints/ViT-B-32.pt'
WEIGHTS = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
MEAN = np.array([.48145466,.4578275,.40821073],np.float32)
STD = np.array([.26862954,.26130258,.27577711],np.float32)
SIZE = 224
CONTEXT = 1.5
# Raster centers, in units of the short side of a square crop.
GRID = ((np.arange(SIZE,dtype=np.float32)+.5)/SIZE-.5)
KINDS = ('flat','tangent','erased')


def sampling(w,h,bbox,kind):
    """Gnomonic inverse at the detection center, with east right and south down.

    Both arms wrap x for strict 2:1 panoramas. Narrow or unverified panoramas
    use the planar control. Keep very wide objects planar in every condition.
    """
    x,y,bw,bh = bbox
    if (kind not in KINDS or min(w,h,bw,bh)<=0 or
            not np.isfinite(bbox).all() or x<-.01 or y<-.01 or x+bw>w+.01 or y+bh>h+.01):
        raise ValueError('invalid visual patch geometry')
    cx,cy = x+bw*.5,y+bh*.5
    cyclic = w==2*h
    lat = np.pi*(.5-cy/h)
    scale = CONTEXT*max(bh,bw*np.cos(lat))
    project = cyclic and kind!='flat' and scale<=h/2. and bw<=w/4.
    if project:
        # Ray = center direction + u * east + v * south.
        length = np.float32(np.pi*scale/h)
        u,v = GRID[None,:]*length,GRID[:,None]*length
        side,up = np.float32(np.cos(lat)),np.float32(np.sin(lat))
        z = side+v*up
        k = np.float32(h/np.pi)
        dx = k*np.arctan2(u,z)
        ys = .5*h-k*np.arctan2(up-v*side,np.sqrt(z*z+u*u))
    else:
        side = CONTEXT*max(bw,bh)
        dx,ys = np.meshgrid(GRID*side,cy+GRID*side)
    erase = (np.abs(dx)<=bw*.5)&(np.abs(ys-cy)<=bh*.5) if kind=='erased' else None
    # OpenCV defines pixel centers at integer indices.
    return (cx+dx-.5).astype(np.float32),(ys-.5).astype(np.float32),cyclic,erase


def patch(rgb,bbox,kind):
    import cv2
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError('expected an RGB byte image')
    h,w = rgb.shape[:2]
    u,v,cyclic,erase = sampling(w,h,bbox,kind)
    if cyclic:
        crop = cv2.remap(rgb,u,np.clip(v,0,h-1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    else:
        crop = cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,
                         borderValue=tuple(int(x) for x in np.rint(255*MEAN)))
    normalized = (crop.astype(np.float32)/255.-MEAN)/STD
    if cyclic:
        normalized[(v<-.5)|(v>=h-.5)] = 0.
    if erase is not None:
        normalized[erase] = 0.
    return np.ascontiguousarray(normalized.transpose(2,0,1))


def checked_file(path,digest):
    ref = sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            ref.update(block)
    if ref.hexdigest()!=digest:
        raise ValueError('unexpected file '+str(path))


def load_clip():
    """Use the original frozen graph in float32 on CPU, including the projections."""
    import torch
    checked_file(CHECKPOINT,WEIGHTS)
    model = torch.jit.load(str(CHECKPOINT),map_location='cpu').eval().float()
    for module in model.modules():
        for method in ('forward','encode_image','encode_text'):
            if not module._c._has_method(method):
                continue
            graph = module._c._get_method(method).graph
            for n in graph.findAllNodes('prim::Constant'):
                if n.hasAttribute('value') and n.kindOf('value')=='s' and n.s('value').startswith('cuda'):
                    n.s_('value','cpu')
            for op in graph.findAllNodes('aten::to')+graph.findAllNodes('aten::zeros'):
                for inp in list(op.inputs())[1:3]:
                    arg = inp.node()
                    if arg.hasAttribute('value') and arg.kindOf('value')=='i' and arg.i('value')==5:
                        arg.i_('value',6)
    return model


def encode(visual,crops):
    import torch
    with torch.inference_mode():
        x = torch.from_numpy(np.stack(crops))
        y = visual(x)
        if y.shape!=(len(x),512) or not torch.isfinite(y).all() or y.norm(dim=-1).min()<=0:
            raise ValueError('invalid CLIP embeddings')
        return torch.nn.functional.normalize(y,dim=-1).numpy()
