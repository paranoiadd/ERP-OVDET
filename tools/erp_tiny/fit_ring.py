"""Choose a gate using only the existing training-scene holdout. Freeze before detector evaluation."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

try:
    from .fit_edge_scene import DOMAINS, sources
    from .fit_scene_style import check, classify, fit, read, save, training_records
    from .ring_cache import cached
    from .ring_gate import RingGate
    from .ring_style import design
    from .audit import table
except ImportError:
    from fit_edge_scene import DOMAINS, sources
    from fit_scene_style import check, classify, fit, read, save, training_records
    from ring_cache import cached
    from ring_gate import RingGate
    from ring_style import design
    from audit import table


OPTIONS = dict(max_iter=70,learning_rate=.08,max_leaf_nodes=8,l2_regularization=2.,
               early_stopping=False,random_state=3407)
VARIANTS = ('bands','relative','equator','rings','combined')


def export(model,mode):
    check(np.array_equal(model.classes_,np.arange(4)),'inconsistent source labels')
    nodes = np.zeros((4*OPTIONS['max_iter'],2*OPTIONS['max_leaf_nodes']-1,5))
    for j,tree in enumerate(t for row in model._predictors for t in row):
        a = tree.nodes
        check(not a['is_categorical'].any(),'categorical nodes are not supported')
        nodes[j,:len(a)] = np.column_stack([a[k] for k in ('left','right','feature_idx','num_threshold','value')])
    return dict(mode=mode,nodes=nodes.tolist(),base=model._baseline_prediction[0].tolist())


def run(root):
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    held,_,gt = training_records()
    index = sources('train')
    panel = read(root/'scene_style.json')
    signature = sha256((root/'style_train.npz').read_bytes()).hexdigest()
    check(signature==panel['train'],'different training sample')
    ids,bands,profiles = cached(root,'train')
    ok = np.array([bool(gt[int(i)]) for i in ids])
    b,r = bands[ok],profiles[ok]
    y = np.array([DOMAINS.index(index[int(i)]) for i in ids[ok]])
    hold = np.array([held[int(i)] for i in ids[ok]])
    check(len(y)==2731 and hold.sum()==528,'changed training filters')
    t = y[hold]
    rows = []
    def report(name,p):
        good = p.argmax(axis=1)==t
        nll = float(-np.log(p[np.arange(len(t)),t].clip(1.e-12,None)).mean())
        rows.append(dict(method=name,loss=nll,correct=int(good.sum()),images=len(t),
                         **{k:int(good[t==j].sum())for j,k in enumerate(DOMAINS)}))
        print(name,rows[-1],flush=True)
    z = design(b,r,'bands')
    report('linear',classify(z[hold],fit(z[~hold],y[~hold])))
    check(abs(rows[-1]['loss']-panel['holdout']['bands']['loss'])<1e-7,'unmatched linear gate')
    for name in VARIANTS:
        x = design(b,r,name)
        model = HGB(**OPTIONS).fit(x[~hold],y[~hold])
        scores = model.predict_proba(x[hold])
        check(np.allclose(scores,RingGate(export(model,name)).predict(b[hold],r[hold]),atol=1e-12,rtol=0.),
              'held-out probability mismatch')
        report(name,scores)
    best = min(rows,key=lambda v:v['loss'])['method']
    check(best!='linear','no challenger improved the training holdout')
    # Also freeze the same learner without any new features as a controlled ablation.
    fitted = {}
    for name in dict.fromkeys(('bands',best)):
        x = design(b,r,name)
        model = HGB(**OPTIONS).fit(x,y)
        fitted[name] = export(model,name)
        check(np.allclose(model.predict_proba(x),RingGate(fitted[name]).predict(b,r),atol=1e-12,rtol=0.),
              'refitted probability mismatch')
    doc = dict(domains=DOMAINS,styles=signature,rings=sha256((root/'rings_train.npz').read_bytes()).hexdigest(),
               settings=OPTIONS,version=sklearn.__version__,selected=best,models=fitted,
               code={f:sha256(Path(__file__).with_name(f+'.py').read_bytes()).hexdigest()
                     for f in ('fit_ring','ring_gate','ring_style','ring_cache')})
    raw = json.dumps(doc,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
    target = root/'ring_gate.json'
    if target.is_file():
        check(target.read_bytes()==raw,'frozen gates do not match')
    else:
        save(target,raw)
    table(root/'ring_holdout.csv',rows)
    print(best,sha256(raw).hexdigest())


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
