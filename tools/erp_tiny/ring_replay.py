"""Replace only scene probabilities on the context pair. Verify the linear replay before any variant."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import numpy as np

try:
    from .teacher_series import StudentGeometry, g, tr
    from .resolution_infer import recover_selectively, replace
    from .ring_cache import cached
    from .ring_gate import RingGate
except ImportError:
    from teacher_series import StudentGeometry, g, tr
    from resolution_infer import recover_selectively, replace
    from ring_cache import cached
    from ring_gate import RingGate


def finalize(merged,student,cases,novel,mode):
    out = list(merged)
    first,second = [tr.by_image([r for r in rows if r['category_id'] in novel]) for rows in (merged,student)]
    for i,ids,_,_,flags,raw,w,h in cases:
        a = first[i]
        det,_ = recover_selectively(a,second.get(i,tr.EMPTY),flags,raw,w,h,mode)
        batch = replace([merged[j] for j in ids],range(len(ids)),a,det,novel)
        for j,r in zip(ids,batch):
            out[j] = r
    return out


def run(root,recipe):
    cfg = g.read(recipe)
    gate_path = root/'ring_gate.json'
    sha = sha256(gate_path.read_bytes()).hexdigest()
    frozen = g.read(gate_path)
    g.check(sha==cfg['gate_sha256'] and cfg['methods']==['linear','bands',frozen['selected']] and
            cfg['family']=='rb_context' and cfg['seeds']==[3407,3408,3409] and cfg['recovery']=='confident'
            and all(sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()==v
                    for k,v in frozen['code'].items()),'changed design or router')
    geo = StudentGeometry(root)
    ids,appearance,profiles = cached(root,'val')
    g.check(np.array_equal(ids,list(geo.order)) and np.array_equal(geo.bands,appearance) and
            frozen['domains']==geo.model['domains'],'different geometry')
    raw = g.assignment('student','bands',appearance,np.zeros((len(ids),50)),geo.scene,geo.style)
    probs = dict(linear=raw,**{k:RingGate(v).predict(appearance,profiles)for k,v in frozen['models'].items()})
    items = []
    code = {name:sha256(Path(__file__).with_name(name+'.py').read_bytes()).hexdigest() for name in
            ('ring_replay','resolution_infer','geometry_replay','teacher_resolution_replay','teacher_confidence')}
    for seed in cfg['seeds']:
        key = cfg['family']+('' if seed==3407 else '_'+str(seed))
        start = 'td_'+key+'_mix'
        linear = 'td_'+key+'_bands'
        student = 'ag_'+key+'_bands'
        baseline = 'td_'+key+'_confident'
        left,cases,proof,extra = tr.inputs(root,dict(dual=linear,student=student),geo.novel)
        origins = g.read(root/linear/'done.json')['proof']['inputs']
        merged,obs,sources = g.observations(root,start,origins,geo.novel,geo.images)
        flat = g.prepare(merged,obs,geo.order)
        before = g.read(root/student/'done.json')['job']['source']
        protected = g.predictions(root,before)
        idx = np.array([j for j,r in enumerate(protected) if r['category_id'] in geo.novel],int)
        pos = np.array([geo.order[protected[j]['image_id']] for j in idx],int)
        det = np.array([[protected[j]['category_id'],protected[j]['score'],*protected[j]['bbox']]for j in idx],float)
        det[:,4:] += det[:,2:4]
        head = {'student':(idx,det,*geo.wh[pos].T,pos)}
        g.check(not extra and g.read(root/baseline/'done.json')['job']['seed']==seed,'different checkpoint')
        proof = dict(proof,gate=sha,code=code,origins=sources,appearance=geo.signature,
                     protected=g.read(root/before/'done.json')['predictions_sha256'],
                     rings=sha256((root/'rings_val.npz').read_bytes()).hexdigest())
        for mode in cfg['methods']:
            weights = {(role,'bands'):probs[mode] for role in ['student','teacher']}
            a = g.shift(merged,flat,weights,geo.model,'bands')
            b = g.shift(protected,head,weights,geo.model,'bands')
            g.compare(merged,a,geo.novel)
            g.compare(protected,b,geo.novel)
            rows = finalize(a,b,cases,geo.novel,cfg['recovery'])
            if mode=='linear':
                g.check(a==left and b==g.predictions(root,student),'changed raw calibration')
                name = baseline
                g.check(rows==g.predictions(root,name),'different detector replay')
                info = g.read(root/name/'audit.json')
            else:
                name = 'rg_'+key+'_'+mode
                info = g.archive(root,name,baseline,mode,'保持检测器不变，替换全景外观门控 '+mode,
                                 rows,dict(proof,mode=mode),external=True)
            q = info['scores']
            g.check(len(rows)==len(merged) and q['Base_AP50']==g.read(root/baseline/'audit.json')['scores']['Base_AP50'],
                    'different prediction budget or Base outputs')
            items.append(dict(job=name,seed=seed,mode=mode,reference=baseline,gate=sha,
                              **{k:q[k] for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP','Novel_AP50','Base_AP50')},
                              predictions_sha256=info['predictions_sha256']))
            g.table(root/'ring_replay.csv',items)
            print(name,round(q['Novel_AP_s'],4),round(q['Novel_AP50_s'],4),round(q['Novel_AP'],4),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=g.DEFAULT.parent/'ring_gate.json')
    run(**vars(cli.parse_args()))
