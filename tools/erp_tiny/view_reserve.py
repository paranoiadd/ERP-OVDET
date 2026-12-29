"""Small-object evidence from untruncated nested views. No labels or new forwards."""
import numpy as np

try:
    from .fusion import intersection, nms
    from .scale_complement import match, size_weight, validate
except ImportError:
    from fusion import intersection, nms
    from scale_complement import match, size_weight, validate


CASES = ('identity', 'slots', 'evidence', 'combined', 'permuted')
DEPTH = 300
PARAMS = dict(depth=DEPTH, min_iou=.30, full_iou=.70, smoothing=1., odds_cap=2.,
              match_padding=.5, score_ceiling=.50, shuffle_seed=3407)


def visible(rows, spec):
    """Discard artificial crop edges using the original view's two-pixel margin."""
    if rows.ndim != 2 or rows.shape[1] != 6 or not np.isfinite(rows).all():
        raise ValueError('invalid full-image detection array')
    mask = (rows[:,4:] > rows[:,2:4]).all(1)
    if spec is not None:
        roi = spec.roi
        margin = 2. / spec.scale[1]
        if roi.y:
            mask &= rows[:,3] > roi.y + margin
        if roi.y + roi.height < roi.image_height:
            mask &= rows[:,5] < roi.y + roi.height - margin
    return mask


def proposals(view, spec, novel):
    """Keep the exact original top 100 separate from the extra 101-300 pool."""
    wide, kept = view['wide'], view['kept']
    if not np.array_equal(kept,wide[:100]) or len(wide)>1000:
        raise ValueError('changed NMS prefix')
    if not np.array_equal(view['rpn'].shape,view['decoded'].shape):
        raise ValueError('a decoded row is needed for each RPN proposal')
    tail = wide[100:DEPTH]
    tail = tail[visible(tail,spec) & np.isin(tail[:,0],novel)]
    return tail.astype(float, copy=False)


def candidate_pool(head, tail, w, h):
    """Eligible novel choices are spatially distinct from all kept same-class rows."""
    validate(head,w,h)
    validate(tail,w,h)
    if len(head)>100:
        raise ValueError('overfull baseline')
    if not len(head) or not len(tail):
        return head.copy()
    extra = nms(tail,max_count=len(tail))
    _,_,fresh = match(head,extra,w,h)
    extra = extra[fresh].copy()
    extra[:,1] *= size_weight(extra,w,h)
    extra[:,1] = np.minimum(extra[:,1],PARAMS['score_ceiling'])
    return np.concatenate([head,extra[extra[:,1]>.01]])


def support(pool, views, w, h):
    """Accumulate signed class agreement before score thresholding and multiclass NMS.

    Average within a view so a dense set of correlated anchors does not give
    that view unlimited votes. The additive denominator shrinks isolated matches.
    """
    validate(pool,w,h)
    signal = np.zeros(len(pool))
    scale = size_weight(pool,w,h)
    use = np.flatnonzero(scale>0.)
    if not len(use):
        return signal
    pad = (.5/min(1333./w,800./h))*np.array([-1.,-1.,1.,1.])
    targets = pool[use,2:] + pad
    for view,spec in views:
        decoded = view['decoded']
        rpn = view['rpn']
        if rpn.shape!=decoded.shape or rpn.ndim!=2 or rpn.shape[1]!=6:
            raise ValueError('different RPN / decoded lengths')
        mask = visible(decoded,spec)
        rows = decoded[mask]
        if not len(rows):
            continue
        iou = intersection(targets,rows[:,2:]+pad)
        affinity = np.clip((iou-PARAMS['min_iou'])/(PARAMS['full_iou']-PARAMS['min_iou']),0.,1.)
        affinity *= rpn[mask,1][None,:]
        same = pool[use,0,None]==rows[None,:,0]
        signed = np.where(same,rows[None,:,1],-rows[None,:,1])
        signal[use] += (affinity*signed).sum(1)/(PARAMS['smoothing']+affinity.sum(1))
    return scale * np.clip(signal,-1.,1.)


def select(pool, n, signal, mode, frame):
    """Rescore, then exchange low-scoring Novel slots without moving protected Base rows."""
    if (mode not in CASES or not 0<=n<=min(100,len(pool)) or signal.shape!=(len(pool),)
            or not np.isfinite(signal).all() or (np.abs(signal)>1.).any()):
        raise ValueError('invalid reserve scenario')
    k = len(pool) if mode in ('slots','combined','permuted') else n
    work = pool[:k].astype(float,copy=True)
    if mode in ('combined','evidence','permuted'):
        vote = signal[:k]
        if mode=='permuted':
            vote = np.random.default_rng(PARAMS['shuffle_seed']+int(frame)).permutation(vote)
        factor = PARAMS['odds_cap'] ** vote
        p = work[:,1].copy()
        work[:,1] = p*factor/(1.+(factor-1.)*p)
    if k>n:
        work[n:,1] = np.minimum(work[n:,1],PARAMS['score_ceiling'])
    chosen = np.argsort(-work[:,1],kind='stable')[:n]
    vacated = np.flatnonzero(~np.isin(np.arange(n),chosen))
    accepted = chosen[chosen>=n]
    out = work[:n].copy()
    out[vacated] = work[accepted]
    return out,len(accepted)
