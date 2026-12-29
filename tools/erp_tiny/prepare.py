"""Expand a portable recipe into independent settings. This command never submits a GPU job."""
import argparse
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path

try:
    from .gate import validate_job
    from .horizon import PROFILES as STRIPS
except ImportError:
    from gate import validate_job
    from horizon import PROFILES as STRIPS

ROOT=Path(__file__).resolve().parents[2]
BUILTIN_SOURCES={'last','best','world','soco'}
DEFAULT=ROOT/'configs/baron/ov_erp/tiny/screen.json'
RUNTIME=(
    '__init__', 'experiment', 'worker', 'gate', 'geometry', 'views', 'crop',
    'training', 'teacher', 'proposals', 'detail_rpn', 'deploy', 'routing',
    'fusion', 'size_policy', 'latitude', 'latitude_detector', 'frames',
    'frame_dataset', 'context', 'frozen_context', 'latitude_training', 'detail_policy', 'pair_policy', 'consensus',
    'projection', 'projection_detector', 'scene', 'stability', 'resume90', 'base_views', 'micro', 'micro_teacher', 'quality', 'small_bags', 'box_vote', 'box_policy', 'horizon', 'pseudo_weight', 'weighted_detector', 'nested', 'nested_detector', 'crop_sources',
    'sector_prior', 'sector_size', 'student_prior', 'admission',
)


def manifest():
    files=['tools/erp_tiny/'+stem+'.py' for stem in RUNTIME]
    return {name:sha256((ROOT/name).read_bytes()).hexdigest() for name in files}


def native_key(source):
    """Reuse the two independent native references already named in earlier recipes."""
    return {'last':'n90', 't_control':'i_control'}.get(source,source+'_check')


def prerequisites(job, entries=()):
    if job['profile'].startswith('combo_nested_prior_'):
        try:
            from .student_prior import parent_key
        except ImportError:
            from student_prior import parent_key
        return {parent_key(job,entries),native_key(job['source'])}
    if job['profile'] in STRIPS or job['profile'].startswith('combo_nested_'):
        # Each replay checks the live result against an independent native pass.
        return {native_key(job['source'])}
    if 'micro' in job['config']:
        return {'teacher','micro'}
    if 'dense' in job['config'] or job['profile'] in ('micro_views','micro_probe'):
        return {'teacher'}
    return set()


def select(recipe,keys=(),seed=None):
    entries=[validate_job(dict(job)) for job in recipe['queue']]
    if any('train_sha' in job for job in entries):
        raise ValueError('restart checkpoints are specific to their archived queue')
    if len({j['id'] for j in entries})!=len(entries):
        raise ValueError('duplicate key in recipe')
    desired=set(keys or (job['id'] for job in entries))
    if desired.difference(job['id'] for job in entries):
        raise KeyError('unknown requested key')
    # Include train-only pseudo-box production and upstream weights exactly once.
    needed=set(desired)
    for job in reversed(entries):
        if job['id'] not in needed:
            continue
        needed.update(prerequisites(job,entries))
        src=job['source']
        fresh=job['config'].startswith('fresh_')
        if fresh!=(src=='soco') or (fresh and (job['action']!='train' or job['steps']!=90000)):
            raise ValueError('fresh runs require 90000 steps from SoCo')
        if src not in BUILTIN_SOURCES:
            needed.add(src)
    chosen=[]
    done=set()
    for job in entries:
        if job['id'] in needed:
            if job['source'] not in BUILTIN_SOURCES and job['source'] not in done:
                raise ValueError('unavailable source '+job['source'])
            missing=prerequisites(job,entries)-done
            if missing:
                raise ValueError('include the required teacher or native pass before dependent jobs: '+str(sorted(missing)))
            selected=dict(job)
            if seed is not None and selected['config']!='teacher':
                selected['seed']=seed
            chosen.append(validate_job(selected))
            done.add(job['id'])
    if not chosen or done!=needed:
        raise ValueError('missing prerequisites')
    return chosen


def write(path,data):
    with path.open('x',encoding='utf8') as f:
        f.write(json.dumps(data,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--recipe',type=Path,default=DEFAULT)
    ap.add_argument('--only',nargs='+')
    ap.add_argument('--seed',type=int)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--box-table',type=Path,help='frozen box_models.json from fit_boxes.py')
    ap.add_argument('--quality-table',type=Path,help='frozen quality.json from fit_quality.py')
    ap.add_argument('--sector-table',type=Path,
                    help='frozen sector_prior.json, with sector_size.json beside it for size ablations')
    ap.add_argument('--stop',type=datetime.fromisoformat)
    args=ap.parse_args()
    queue=select(json.loads(args.recipe.read_bytes()),args.only,args.seed)
    for i,j in enumerate(queue,1):
        print(f"{i:2d}  {j['id']:20s} {j['config']:20s} {j['profile']:10s} steps={j['steps']} seed={j['seed']}")
    if args.out:
        if not args.stop or not args.stop.tzinfo:
            ap.error('specify --stop with an explicit UTC offset')
        prior_keys={j['profile'] for j in queue if j['profile'].startswith('combo_nested_prior_')}
        nested=[]
        if any(j['profile'].startswith('combo_nested_') for j in queue):
            try:
                from .student_prior import PROFILES, load_prior
            except ImportError:
                from student_prior import PROFILES, load_prior
            nested=[PROFILES[j['profile']] for j in queue if j['profile'].startswith('combo_nested_')]
        if prior_keys:
            if not args.sector_table or args.sector_table.name!='sector_prior.json':
                ap.error('provide --sector-table pointing to the frozen sector_prior.json')
            sector_root=args.sector_table.parent
            prior_hashes={k:load_prior(k,sector_root)[1] for k in sorted(prior_keys)}
        use_boxes=(any(p.boxes for p in nested) or
                   any(j['profile'].startswith(('combo_multi_box_','combo30_box_')) for j in queue))
        if use_boxes:
            try:
                from .box_vote import load_models
            except ImportError:
                from box_vote import load_models
            if not args.box_table:
                ap.error('provide --box-table from the training-only localization run')
            _,box_digest=load_models(args.box_table)
        use_quality=any(p.scores for p in nested) or any(j['profile'].startswith('combo_multi_quality_')
                        or j['profile']=='combo_multi_box_joint' for j in queue)
        if use_quality:
            try:
                from .quality import load_table
            except ImportError:
                from quality import load_table
            if not args.quality_table:
                ap.error('provide --quality-table from the training-only calibration run')
            _,pinned=load_table(args.quality_table)
        args.out.mkdir(parents=True,exist_ok=False)
        if use_boxes:
            target=args.out/'box_models.json'
            target.write_bytes(args.box_table.read_bytes())
            if load_models(target)[1]!=box_digest:
                raise ValueError('coordinate calibration changed while copying')
        if use_quality:
            target=args.out/'quality.json'
            target.write_bytes(args.quality_table.read_bytes())
            load_table(target,pinned)
        if prior_keys:
            tables=['sector_prior.json']
            if any('sector_size_sha256' in v for v in prior_hashes.values()):
                tables.append('sector_size.json')
            for file in tables:
                (args.out/file).write_bytes((sector_root/file).read_bytes())
            for key,pins in prior_hashes.items():
                load_prior(key,args.out,pins)
        write(args.out/'plan.json',dict(queue=queue,final=True,stop=args.stop.isoformat()))
        write(args.out/'artifacts.json',manifest())
        if any(j['profile'].endswith(('_ctx','_odds','_scene')) for j in queue):
            try:
                from .frozen_context import export
            except ImportError:
                from frozen_context import export
            export(args.out)
        if any(j['profile']=='combo_scene' for j in queue):
            try:
                from .scene import export as export_scene
            except ImportError:
                from scene import export as export_scene
            export_scene(args.out/'scene.json')
        # The guarded dispatcher creates the actual per-job directories on the server.
        recipes=args.out/'settings'
        recipes.mkdir()
        for job in queue:
            write(recipes/(job['id']+'.json'),job)
