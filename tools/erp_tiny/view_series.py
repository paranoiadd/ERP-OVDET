"""Separate the effect of teacher density from image recovery, at three warm-start seeds."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from .audit import annotation, check, masks, read, save, table
    from .paired import resample
    from .series import ORIGINAL, effect, measure
    from .support import classes
except ImportError:
    from audit import annotation, check, masks, read, save, table
    from paired import resample
    from series import ORIGINAL, effect, measure
    from support import classes


ARMS = dict(c='control', d='dense', r='dense_recover')
SEEDS = (3407, 3408, 3409)
PROFILES = dict(vote='combo_multi_vote', scene='combo_scene')


RETURN_ARMS = dict(keep='dense_focus',whole='dense',frames='dense_recover')
RETURN_EXTRA = dict(band_joint='combo_nested_band_joint',band45='combo_band45',
                    budget='combo_nested_budget_band_joint')
RETURN_PAIRS = (('whole','keep'),('frames','whole'),('frames','keep'))
RETURN_BAGS = dict(whole='dense', rb_tight='dense_bag_tight', rb_shift='dense_bag_shift',
                   rb_context='dense_bag_context')
BAG_CONTROL_PAIRS = (('rb_tight','whole'),('rb_context','whole'),('rb_shift','whole'),
                     ('rb_tight','rb_shift'),('rb_tight','rb_context'),('rb_context','rb_shift'))
RETURN_PARENT = 'f_dense_focus'
RETURN_HASH = '2dcd51e48827a4bf590cad217365d36243a36cecf4656ba31635aa9ddb90781c'


def paired_job(a, b, train, deployment, seed, arm, profile, initial='last', digest=ORIGINAL):
    check(a['job']==train and b['job']==deployment and train['action']=='train' and
          train['config']==arm and train['steps']==4000 and train['source']==initial
          and train['profile']=='native' and train['seed']==seed==deployment['seed'],
          'incompatible training conditions')
    check(deployment['source']==train['id'] and deployment['action']=='infer'
          and deployment['config']=='world_full' and deployment['profile']==profile,
          'inconsistent inference policy')
    check(a['input_sha256']==digest and a['checkpoint_sha256']==b['input_sha256'],
          'incompatible checkpoint lineage')


DENSITY_PAIRS = (('d','c'),('r','c'),('r','d'))
BAG_PAIRS = (('tight','d'),('shift','d'),('tight','shift'))
NESTED = dict(band45='combo_band45',thin_pair='combo_nested_thin_pair',
              resthin_pair='combo_nested_resthin_pair',band_joint='combo_nested_band_joint')


def contrasts(profiles=PROFILES, pairs=DENSITY_PAIRS):
    policies = ('native', *profiles)
    for a,b in pairs:
        def delta(policy):
            return {a+'_'+policy:1, b+'_'+policy:-1}
        for i, policy in enumerate(policies):
            yield a+'_vs_'+b, policy, delta(policy)
            for ref in policies[:i]:
                coef = delta(policy)
                coef.update({name:-v for name,v in delta(ref).items()})
                yield a+'_vs_'+b, policy+'_minus_'+ref, coef


CROP_ARMS = dict(c='control', d='dense', f='focus', df='dense_focus',
                 t='dense_target_only', w='dense_window_only')


def crop_effects():
    # The original 2 x 2 interaction includes a change in where the student looks.
    # Decompose it by holding the crop selector fixed while changing targets.
    formulas = {
        'density_without_crop': dict(d=1,c=-1),
        'crop_original': dict(f=1,c=-1),
        'crop_dense': dict(df=1,d=-1),
        'both_vs_original': dict(df=1,c=-1),
        'density_by_crop': dict(df=1,f=-1,d=-1,c=1),
        'target_by_crop': dict(t=1,f=-1,d=-1,c=1),
        'targets_given_original_windows': dict(t=1,f=-1),
        'targets_given_dense_windows': dict(df=1,w=-1),
        'windows_given_original_targets': dict(w=1,f=-1),
        'windows_given_dense_targets': dict(df=1,t=-1),
        'targets_by_windows': dict(df=1,t=-1,w=-1,f=1),
    }
    for label, terms in formulas.items():
        native = {k+'_native':v for k,v in terms.items()}
        fixed = {k+'_fixed3':v for k,v in terms.items()}
        yield label, 'native', native
        yield label, 'fixed3', fixed
        yield label, 'fixed3_minus_native', {**fixed, **{k:-v for k,v in native.items()}}


def extra_effects(arms, budget=False, prior=False):
    for arm in arms:
        policies = ('thin_pair','resthin_pair','band_joint') + (('budget',) if budget else ())
        if prior:
            policies += ('prior',)
        for policy in policies:
            refs = ['fixed3','vote','scene']
            if policy=='resthin_pair':
                refs.extend(('thin_pair','band45'))
            if policy=='budget':
                refs.extend(('band_joint','band45','resthin_pair'))
            if policy=='prior':
                refs.extend(('band_joint','budget'))
            for ref in refs:
                yield arm+'_deployment',policy+'_minus_'+ref,{arm+'_'+policy:1,arm+'_'+ref:-1}


def keys(tag, arm, seed, policy):
    suffix = '' if seed==3407 else '_'+str(seed)
    if tag in RETURN_ARMS:
        if arm!=RETURN_ARMS[tag] or policy not in ('native','scene','fixed3',*RETURN_EXTRA):
            raise ValueError('unexpected return arm or policy')
        source = 'r_'+tag+suffix
        if policy in RETURN_EXTRA:
            prefix = dict(band_joint='v',band45='z',budget='y')[policy]
            return source, prefix+'_'+tag+('_band45' if policy=='band45' else '_band_joint')+suffix
        return source, source if policy=='native' else 'r_'+tag+'_'+policy+suffix
    if tag.startswith('rb_'):
        if tag not in RETURN_BAGS or arm!=RETURN_BAGS[tag] or policy not in ('native','fixed3',*RETURN_EXTRA):
            raise ValueError('unexpected continuation bag arm or policy')
        source = tag+suffix
        if policy in RETURN_EXTRA:
            prefix = dict(band_joint='vb_',band45='zb_',budget='yb_')[policy]
            return source, prefix+tag[3:]+('_band45' if policy=='band45' else '_band_joint')+suffix
        return source, source if policy=='native' else tag+'_fixed3'+suffix
    if tag in ('tight','shift'):
        if policy not in ('native','vote'):
            raise ValueError('unexpected small bag inference')
        source,deploy = 't_bag_'+tag+suffix,'i_bag_'+tag+suffix
    else:
        source,deploy = 't_'+arm+suffix,'i_'+tag+'_'+policy+suffix
    if policy=='budget':
        deploy = 'y_'+tag+'_budget'+suffix
    if policy=='prior':
        deploy = 'p_'+tag+'_budget'+suffix
    if (tag,policy,seed)==('df','fixed3',3407):
        deploy = 'w_dense_ref_fixed3'  # This seed already ran under the weight ablation.
    return source,source if policy=='native' else deploy


def return_origin(base, planned):
    parent = read(base/RETURN_PARENT/'done.json')
    t = parent['job']
    check(t==planned[RETURN_PARENT] and t['source']=='soco' and t['steps']==90000 and
          t['action']=='train' and t['seed']==3407 and t['config']=='fresh_dense_focus' and
          parent['checkpoint_sha256']==RETURN_HASH,'unexpected 90k crop source')
    return RETURN_PARENT, RETURN_HASH


def return_effects():
    for tag in RETURN_ARMS:
        for other in ('fixed3','scene','band45','band_joint'):
            yield tag+'_deployment','budget_minus_'+other,{tag+'_budget':1,tag+'_'+other:-1}


def cpu_record(base,key,planned,job):
    try:
        from .student_prior import check_common, load_prior, parent_key
    except ImportError:
        from student_prior import check_common, load_prior, parent_key
    original = parent_key(job,planned.values())
    parent = read(base/original/'done.json')
    info = read(base/key/'done.json')
    expected = dict(job,id=key,description='CPU 回放，'+job['description'])
    check(info.get('cpu_prior') and info['job']==expected and info['recipe_id']==job['id']
          and info['reference']==original and parent['job']==planned[original]
          and parent['predictions_sha256']==info['reference_sha256']
          and parent['windows_sha256']==info['windows_sha256']
          and info['predictions_sha256']==read(base/key/'audit.json')['predictions_sha256'],
          'prior replay identity changed')
    check_common(parent,info,original)
    load_prior(job['profile'],base,{k:info[k] for k in ('sector_sha256','sector_size_sha256') if k in info})
    return expected


def run(base,complete=False,fixed3=False,nested=False,bags=False,crops=False,budget=False,
        return_full=False,prior=False,prior_cpu=False,return_budget=False,return_bags=False):
    if return_bags and (return_full or return_budget):
        raise ValueError('the small bag continuations have a separate analysis')
    return_full = return_full or return_budget or return_bags
    if prior and prior_cpu:
        raise ValueError('choose CPU or GPU prior measurements')
    prior = prior or prior_cpu
    budget = budget or prior
    nested = nested or budget
    if (bags and crops) or ((bags or crops) and (fixed3 or nested)):
        raise ValueError('bag and crop trials are separate seed panels')
    if return_full and (bags or crops or nested or fixed3):
        raise ValueError('return-full is a separate matched continuation panel')
    prefix = 'bag' if bags else 'view'
    arms = dict(d='dense', tight='dense_bag_tight', shift='dense_bag_shift') if bags else ARMS
    profiles = dict(vote=PROFILES['vote']) if bags else dict(PROFILES)
    if fixed3 or nested:
        profiles['fixed3'] = 'combo30'
    if nested:
        profiles.update(NESTED)
    if budget:
        profiles['budget'] = 'combo_nested_budget_band_joint'
    if prior:
        profiles['prior'] = 'combo_nested_prior_budget_sector'
    if prior_cpu:
        prefix = 'cpu_prior'
        recipe = Path(__file__).resolve().parents[2]/'configs/baron/ov_erp/tiny/prior_views.json'
        cpu_jobs = {j['id']:j for j in read(recipe)['queue']}
    if crops:
        prefix, arms, profiles = 'crop', CROP_ARMS, dict(fixed3='combo30')
    if return_full:
        prefix, arms = 'return', RETURN_ARMS
        profiles = dict(fixed3='combo30',scene='combo_scene')
        if return_budget:
            profiles.update(RETURN_EXTRA)
        if return_bags:
            prefix,arms,profiles = 'return_bag',RETURN_BAGS,dict(fixed3='combo30',**RETURN_EXTRA)
    gt = annotation('novel')
    ids, image, groups = masks(gt)
    tests, counts = resample(gt,2000,'scene')
    _,meta,_ = classes(gt)
    common = np.array([bool(r['supported']) for r in meta.values() if r['small_gt']])
    planned = {j['id']:j for j in read(base/'plan.json')['queue']}
    initial,digest = return_origin(base,planned) if return_full else ('last',ORIGINAL)
    records,rows = defaultdict(dict),[]
    for seed in SEEDS:
        for tag,arm in arms.items():
            upstream,_ = keys(tag,arm,seed,'native')
            if not (base/upstream/'audit.json').is_file():
                continue
            parent = read(base/upstream/'done.json')
            if return_bags and tag!='whole':
                stats = parent['bag_stats']
                check(stats['mode']==tag[3:] and stats['images']==4000 and
                      0<stats['eligible']==stats['replaced']<=4000 and stats['seeds']==stats['seeds_after']
                      and parent['supervision_sha256']==read(base/'teacher/done.json')['teacher_sha256'],
                      'wrong bag activation or supervision')
            for policy in ('native', *profiles):
                _,key = keys(tag,arm,seed,policy)
                if prior_cpu and policy=='prior':
                    key = 'cpu_'+key
                if not (base/key/'audit.json').is_file():
                    continue
                if prior_cpu and policy=='prior':
                    planned[key] = cpu_record(base,key,planned,cpu_jobs[key[4:]])
                output = read(base/key/'done.json')
                if policy!='native':
                    paired_job(parent,output,planned[upstream],planned[key],seed,arm,profiles[policy],initial,digest)
                else:
                    check(output['job']==planned[key] and output['input_sha256']==digest and
                          planned[key]['config']==arm and planned[key]['seed']==seed and
                          planned[key]['steps']==4000 and planned[key]['source']==initial and
                          planned[key]['action']=='train' and planned[key]['profile']=='native',
                          'unexpected warm source')
                val,draws = measure(base,key,gt,counts,common)
                with np.load(base/key/'per_gt.npz',allow_pickle=False) as cache:
                    check(np.array_equal(cache['ids'],ids),'different GT order')
                    hit = cache['matches'][:,0].astype(int)
                for group in ('coco_small','lt16','u8'):
                    ix = groups[group]
                    total = np.bincount(image[ix], minlength=len(gt.imgs))
                    per = np.bincount(image[ix], weights=hit[ix], minlength=len(gt.imgs))
                    den = counts @ total
                    check(np.all(den>0),'empty group')
                    draws[group+'_match50'] = 100.*(counts @ per)/den
                records[tag+'_'+policy][seed] = (val,draws)
                rows.append(dict(seed=seed, arm=arm, policy=policy, job=key,
                                 small_hits=int(hit[groups['coco_small']].sum()),**val))
    check(rows and (not complete or len(rows)==len(arms)*len(SEEDS)*(1+len(profiles))),
          'missing seed or policy')
    summary,raw = [],{}
    pairs = RETURN_PAIRS if return_full else BAG_PAIRS if bags else DENSITY_PAIRS
    if return_bags:
        pairs = BAG_CONTROL_PAIRS
    effects = list(crop_effects() if crops else contrasts(profiles,pairs))
    if nested:
        effects.extend(extra_effects(arms,budget,prior))
    if return_budget:
        effects.extend(return_effects())
    for label,policy,weights in effects:
        rec = effect(records,weights,len(tests))
        if rec is None:
            continue
        raw[label+'_'+policy] = rec
        for metric,v in rec['effect'].items():
            interval = rec['scene_intervals'].get(metric,(None,None))
            levels = dict(zip(rec['matched_seeds'],v['per_seed']))
            summary.append(dict(contrast=label, policy=policy, seeds=len(levels),
                                metric=metric, delta=v['mean'], sd=v['sd'], low=interval[0], high=interval[1],
                                **{'seed_'+str(seed):levels.get(seed) for seed in SEEDS}))
    table(base/f'{prefix}_series.csv',rows)
    table(base/f'{prefix}_effects.csv',summary)
    save(base/f'{prefix}_effects.json',dict(effects=raw,draws=2000,scope='within_source_scene',
                                      source=digest,seed_role='fine_tune_only'))
    print(len(rows),'observed cells',len(raw),'available contrasts')


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--fixed3',action='store_true',help='also include the constant native + 3x pair')
    cli.add_argument('--nested',action='store_true',help='include the fixed 3x and nested view alternatives')
    cli.add_argument('--budget',action='store_true',help='include all nested policies plus source-dependent views')
    cli.add_argument('--prior',action='store_true',help='include the same image budget with frozen sector calibration')
    cli.add_argument('--prior-cpu',action='store_true',help='separate cached-view prior report with the same matched arms')
    cli.add_argument('--bags',action='store_true',help='audit teacher box vs shifted small bag controls')
    cli.add_argument('--crops',action='store_true',help='separate sampling windows from pseudo targets')
    cli.add_argument('--return-budget',action='store_true',help='include 3x band, 4.5x band and budget routing for matched 4k extensions')
    cli.add_argument('--return-bags',action='store_true',help='matched bag continuations of the 90k student')
    cli.add_argument('--return-full',action='store_true',help='matched 4k extensions of the common 90k crop checkpoint')
    run(**vars(cli.parse_args()))
