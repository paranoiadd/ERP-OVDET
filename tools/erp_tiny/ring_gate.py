"""Array-only predictor for frozen, shallow trees on ERP texture. Inputs never include a dataset label."""
import numpy as np

try:
    from .ring_style import design, rings
    from .scene_style import descriptor
except ImportError:
    from ring_style import design, rings
    from scene_style import descriptor


class RingGate:
    def __init__(self,model):
        self.mode = model['mode']
        self.base = np.array(model['base'],dtype=float)
        nodes = np.array(model['nodes'],dtype=float)
        if (self.base.shape!=(4,) or nodes.ndim!=3 or nodes.shape[0]%4 or nodes.shape[2]!=5 or
                not np.isfinite(nodes).all() or not np.isfinite(self.base).all() or
                np.any(nodes[:,:,:2]<0) or np.any(nodes[:,:,:2]>=nodes.shape[1])):
            raise ValueError('invalid frozen trees')
        self.nodes = nodes
        self.index = np.arange(len(nodes))[None,:]

    def predict(self,bands,profiles):
        x = design(bands,profiles,self.mode)
        if (self.nodes[:,:,2]<0).any() or (self.nodes[:,:,2]>=x.shape[1]).any():
            raise ValueError('incorrect input dimension')
        result = []
        for i in range(0,len(x),128):
            b = x[i:i+128]
            idx = np.zeros((len(b),len(self.nodes)),np.int32)
            batch = np.arange(len(b))[:,None]
            for _ in range(self.nodes.shape[1]):
                node = self.nodes[self.index,idx]
                left,right,feat,threshold,value = np.moveaxis(node,-1,0)
                step = np.where(b[batch,feat.astype(int)]<=threshold,left,right).astype(int)
                leaves = (left==0)&(right==0)
                if leaves.all():
                    break
                idx = np.where(leaves,idx,step)
            else:
                raise ValueError('cyclic tree')
            logits = self.base+value.reshape(len(b),-1,4).sum(axis=1)
            probs = np.exp(logits-logits.max(axis=1,keepdims=True))
            result.append(probs/probs.sum(axis=1,keepdims=True))
        return np.vstack(result) if result else np.empty((0,4))

    def image(self,bgr):
        return self.predict(descriptor(bgr)[None],rings(bgr)[None])[0]
