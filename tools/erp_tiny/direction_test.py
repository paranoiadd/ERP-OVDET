"""Separate global cues, correct query direction and the 100-box cutoff under frozen weights."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .admission import Admission
    from .admission_replay import (DEFAULT, V2, annotation, by_image, check, classes, digest,
                                   input_record, load_sector, native_key, observations, predict,
                                   read, table)
    from .local_result import archive
    from .paired import resample
    from .sector_prior import cues, odds
    from .series import effect, measure
    from .student_prior import adjust
    from .view_series import RETURN_HASH, RETURN_PARENT, SEEDS, paired_job
except ImportError:
    from admission import Admission
    from admission_replay import (DEFAULT, V2, annotation, by_image, check, classes, digest,
                                  input_record, load_sector, native_key, observations, predict,
                                  read, table)
    from local_result import archive
    from paired import resample
    from sector_prior import cues, odds
    from series import effect, measure
    from student_prior import adjust
    from view_series import RETURN_HASH, RETURN_PARENT, SEEDS, paired_job


PRIORS = ('none','global','zero_local','opposite','sector')
CUTOFFS = ('fixed','protected')
STORED = {('none','fixed'):'',('sector','fixed'):'sector_only',('sector','protected'):'protected'}


def without_direction(model):
    """Keep the fitted global coefficients and intercept identical."""
    a = model.weights.copy()
    a[len(model.base):] = 0.
    return replace(model,weights=a)


def query(model,boxes,native,w,h,opposite):
    """Move only the query by 180 degrees in strict 2:1 frames. Never move detections."""
    out = boxes.astype(np.float32).astype(float)
    ix = np.isin(out[:,0],model.novel)
    if ix.any():
        selected = out[ix]
        x = ((selected[:,2]+selected[:,4])/(2.*w)).clip(0.,1.)
        if opposite and w==2*h:
            x = (x+.5)%1.
        labels = np.searchsorted(model.novel,selected[:,0].astype(int))
        f = cues(native,x,w,h,model.base)
        shift = (f*model.weights.T[labels]).sum(1)+model.offset[labels]
        out[ix,1] = odds(selected[:,1],shift)
    return out.astype(np.float32).astype(float)


def key(job,prior,cut):
    if (prior,cut) in STORED:
        tag = STORED[prior,cut]
        return 'ad_'+job+'_'+tag if tag else job
    return 'dir_'+job+'_'+prior+'_'+cut


def inputs(root,plan,job,tag):
    target = plan[job]
    meta = read(root/job/'done.json')
    if tag=='frames':
        parent = target['source']
        paired_job(read(root/parent/'done.json'),meta,plan[parent],target,target['seed'],'dense_recover',
                   'combo_nested_budget_band_joint',RETURN_PARENT,RETURN_HASH)
    else:
        check(meta['input_sha256']==RETURN_HASH and target['seed']==3407 and
              target['source']==RETURN_PARENT and target['profile']=='combo_nested_budget_band_joint',
              'not the fixed 90k model')
    return target['seed']


def compare(root,plan,images,labels,models,pin,job):
    priors = dict(models,zero_local=without_direction(models['sector']))
    native = native_key(plan[job]['source'])
    coarse,raw = input_record(root,native,plan)
    whole = by_image(raw)
    bank,src,confirmed = observations(root,job,plan,images,labels,models['sector'])
    check(confirmed==coarse,'different native records')
    empty = np.empty((0,6))
    code = digest({name:sha256(Path(__file__).with_name(name+'.py').read_bytes()).hexdigest()
                   for name in ('admission_replay','admission','direction_test','student_prior',
                                'sector_prior','nested','quality','fusion')})
    novel = models['sector'].novel
    for prior in PRIORS:
        revised = []
        for i,w,h,n,det,frozen in bank:
            rows = whole.get(i,empty)
            if prior=='none':
                scores = det
            elif prior=='opposite':
                scores = query(models['sector'],det,rows,w,h,True)
                check(w==2*h or np.array_equal(scores,frozen),'changed unverified panorama')
            elif prior=='sector':
                scores = query(models['sector'],det,rows,w,h,False)
                check(np.array_equal(scores,frozen),'direction replay does not match')
            else:
                scores = adjust(priors[prior],det,rows,w,h,zero_based=False).astype(np.float32).astype(float)
            revised.append((i,w,h,n,det,scores))
        for cut in CUTOFFS:
            protect = cut=='protected'
            out,counts = predict(revised,novel,Admission(True,protect,protect))
            name = key(job,prior,cut)
            proof = dict(input_sha256=src['input_sha256'],sector_sha256=pin,code_sha256=code,
                         windows_sha256=src['windows_sha256'],native_sha256=coarse['predictions_sha256'])
            if (prior,cut) not in STORED:
                archive(root,name,job,prior+'_'+cut,'整图与方向对照，'+prior+'，'+cut,out,proof)
            expected = read(root/name/'audit.json')
            # Native MMDetection JSON uses different whitespace from the CPU archive.
            original = (root/name/'predictions.bbox.json').read_bytes()
            check(expected['predictions_sha256']==sha256(original).hexdigest() and
                  out==read(root/name/'predictions.bbox.json') and
                  expected['scores']['Base_AP50']==read(root/job/'audit.json')['scores']['Base_AP50'],
                  'mismatched detector or changed Base')
            print(job,prior,cut,counts['replacements'],round(expected['scores']['Novel_AP_s'],4),flush=True)
            yield name,prior,cut,counts['replacements']


def contrasts():
    for cut in CUTOFFS:
        for a,b in (('global','none'),('sector','global'),('sector','zero_local'),('sector','opposite')):
            yield a+'_vs_'+b+'_'+cut,{a+'_'+cut:1,b+'_'+cut:-1}
    for a in PRIORS:
        yield 'protected_vs_fixed_'+a,{a+'_protected':1,a+'_fixed':-1}
    for b in ('global','opposite'):
        yield 'interaction_vs_'+b,{'sector_protected':1,'sector_fixed':-1,
                                    b+'_protected':-1,b+'_fixed':1}


def run(root,recipe,complete=False):
    settings = read(recipe)
    check(tuple(settings['priors'])==PRIORS and tuple(settings['cutoffs'])==CUTOFFS and
          set(settings['series'])=={'frames','focus'},'wrong direction study')
    plan = {j['id']:j for j in read(root/'plan.json')['queue']}
    manifest = read(V2/'annotations/val_full.json')
    images = [{k:im[k] for k in ('id','width','height')} for im in manifest['images']]
    labels = [c['id'] for c in manifest['categories']]
    check(sum(x['width']==2*x['height'] for x in images)==870,'changed geometry')
    models = {k:load_sector(root/'sector_prior.json',k,settings['sector'])[0] for k in ('sector','global')}
    gt = annotation('novel')
    tests,counts = resample(gt,2000,'scene')
    _,meta,_ = classes(gt)
    common = np.array([bool(r['supported']) for r in meta.values() if r['small_gt']])
    rows,effects = [],[]
    for tag,jobs in settings['series'].items():
        records = defaultdict(dict)
        for job in jobs:
            if not (root/key(job,'sector','protected')/'done.json').exists():
                check(not complete,'missing protected selection '+job)
                continue
            seed = inputs(root,plan,job,tag)
            for name,prior,cut,swaps in compare(root,plan,images,labels,models,settings['sector'],job):
                metrics,draws = measure(root,name,gt,counts,common)
                cell = records[prior+'_'+cut]
                check(seed not in cell,'duplicate selection')
                cell[seed] = metrics,draws
                rows.append(dict(series=tag,job=name,reference=job,seed=seed,prior=prior,cutoff=cut,
                                 replacements=swaps,**metrics))
            table(root/'direction_series.csv',rows)
        if not records:
            continue
        for name,contrast in contrasts():
            r = effect(records,contrast,len(tests))
            check(r and (not complete or r['matched_seeds']==(list(SEEDS) if tag=='frames' else [3407])),
                  'unmatched direction trials')
            for metric,level in r['effect'].items():
                low,high = r['scene_intervals'].get(metric,('',''))
                values = dict(zip(r['matched_seeds'],level['per_seed']))
                effects.append(dict(series=tag,contrast=name,metric=metric,seeds=len(values),
                                    delta=level['mean'],low=low,high=high,
                                    **{'seed_'+str(k):values.get(k) for k in SEEDS}))
    check(rows and (not complete or len(rows)==40),'missing conditions')
    table(root/'direction_effects.csv',effects)
    print(len(rows),'cells',len(effects),'measures')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'direction_test.json')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
