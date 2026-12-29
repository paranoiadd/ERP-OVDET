"""Reconcile local evidence against submitted inputs and trained checkpoints without re-running a model."""
from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import check, read, save
from gate import UUIDS
from report import verify
from resume90 import history, segments, verify_origin

# Pin the reviewed inputs separately from the GPU launcher. The local audit
# never imports the Linux worker or needs a local copy of these large files.
INPUTS={
    'soco':'076a70e8fc582385b4d9cbbc4316b82786d85c6b4a54ade7089232936bcd6830',
    'last':'3be3c623ad6692d505a6e4b02a34d29881be6613063132a3a0ca507853b59b44',
    'best':'537ab6b5c38054be9e732df5cfcbf55abf90e56dfdf12219465e120635e2ca1a',
    'world':'14996a36e4e0c2ee6d1cf40bdff6081d1a7012d96d527e58d8f07bc46f5d1921'}


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):
            h.update(block)
    return h.hexdigest()


def check_archive(base,name,failed=False):
    folder=base/name
    archive=base/(name+'.zip')
    receipt=read(folder/'collected.json')
    check(archive.stat().st_size==receipt['size'] and digest(archive)==receipt['sha256'],name+' archive')
    with ZipFile(archive) as z:
        fields=('run.json','settings.json','exit.json','manifest.json')
        for key in fields if failed else fields+('done.json',):
            check(z.read(key)==(folder/key).read_bytes(),name+' archived '+key)
    return receipt['sha256']


def check_data(folder,meta):
    known={'proposals_sha256':'proposals.npz','teacher_sha256':'teacher.json',
           'view_stages_sha256':'view_stages.npz',
           'windows_sha256':'windows.npz','views_sha256':'base_views.npz',
           'micro_candidates_sha256':'micro_candidates.jsonl.gz','predictions_sha256':'predictions.bbox.json',
           'context_sha256':'../context_all.json','scene_sha256':'../scene.json',
           'calibration_sha256':'../quality.json','box_sha256':'../box_models.json',
           'sector_sha256':'../sector_prior.json','sector_size_sha256':'../sector_size.json'}
    if meta.get('job',{}).get('save')=='view_stages':
        check(meta.get('view_stages_sha256') and meta.get('view_stages')==1228+meta.get('windows',-1),
              'incomplete nested proposal capture')
    for attr,file in known.items():
        if attr in meta:
            check(digest(folder/file)==meta[attr],folder.name+' '+file)
    profile=meta['job']['profile']
    proof={k:meta[k] for k in ('sector_sha256','sector_size_sha256') if k in meta}
    if profile.startswith('combo_nested_prior_'):
        from student_prior import load_prior
        load_prior(profile,folder.parent,proof)
    else:
        check(not proof,'unexpected class prior for '+folder.name)
    nested = None
    if profile.startswith('combo_nested_'):
        from student_prior import PROFILES
        nested = PROFILES[profile]
        from audit import V2
        images=read(V2/'annotations/val_full.json')['images']
        windows=sum(len(nested.specs(im['width'],im['height'])) for im in images)
        check(nested.boxes==('box_sha256' in meta) and nested.scores==('calibration_sha256' in meta)
              and len(images)==1228 and meta['windows']==windows, 'wrong nested observations')
    if (nested and nested.boxes) or profile.startswith(('combo_multi_box_','combo30_box_')):
        from box_vote import load_models
        check(load_models(folder.parent/'box_models.json')[1]==meta['box_sha256'], 'wrong localization weights')
    if (nested and nested.scores) or profile.startswith('combo_multi_quality_') or profile=='combo_multi_box_joint':
        from quality import load_table
        load_table(folder.parent/'quality.json',meta['calibration_sha256'])
    if meta['job']['profile'] in ('micro_probe','micro_views'):
        from micro import LAYOUT
        parent=read(folder.parent/'teacher/done.json')
        info=read(folder/'teacher.json')['info']
        complete=meta['job']['profile']=='micro_views'
        check(info['micro_complete']==complete and meta['images']==(2865 if complete else 9)
              and meta['parent_sha256']==parent['teacher_sha256']==info['parent_sha256']
              and info['micro_candidates_sha256']==meta['micro_candidates_sha256']
              and info['micro_counts']==meta['counts']
              and meta['forward_count']==meta['images']*sum(t[1] for t in LAYOUT),
              folder.name+' zoomed teacher export')
    if meta['job']['config'] in ('dense_target_only','dense_window_only'):
        from crop_sources import expected
        teacher=read(folder.parent/'teacher/done.json')['teacher_sha256']
        hashes=expected(meta['job']['config'],teacher)
        check(all(meta.get(k)==v for k,v in hashes.items()) and meta['counters']['zoom_samples']>0,
              folder.name+' mixed teacher identities')
    if meta['job']['config'].startswith('dense_bag_'):
        stats=meta['bag_stats']
        check(stats['mode']==meta['job']['config'][len('dense_bag_'):]
              and stats['seeds']==stats['seeds_after'] and 0<stats['replaced']<=stats['eligible']<=stats['images']
              and meta['supervision_sha256']==read(folder.parent/'teacher/done.json')['teacher_sha256'],
              folder.name+' small bag provenance')
    if '_weight_' in meta['job']['config']:
        from pseudo_weight import frozen
        key,mode,branch=meta['job']['config'].replace('_weight_','_').split('_')
        teacher='micro' if key=='micro' else 'teacher'
        path,pin=frozen(teacher)
        table=read(path)
        stats=meta['weight_stats']
        check(stats['calibration_sha256']==pin and stats['mode']==mode and stats['branch']==branch
              and stats['changed_human']==0 and 0<max(stats['cls_rois'],stats['reg_rois'])<=stats['rois']
              and (stats['cls_rois']>0)==(branch in ('cls','both'))
              and (stats['reg_rois']>0)==(branch in ('reg','both'))
              and abs(stats['old_mass']-stats['new_mass'])<1e-6
              and stats['changed']==table['mode_stats'][mode]['changed']
              and meta['supervision_sha256']==table['teacher_sha256']==read(folder.parent/teacher/'done.json')['teacher_sha256'],
              folder.name+' branch-specific reweighting')
    if 'micro' in meta['job']['config']:
        check(meta['supervision_sha256']==read(folder.parent/'micro/done.json')['teacher_sha256'],
              folder.name+' zoomed teacher provenance')
    if meta['job']['profile'] in ('base_probe','base_views'):
        from base_views import manifest, schedule, check_views, TRAIN_SHA
        import numpy as np
        images=manifest(meta['job']['profile']=='base_probe')
        check(meta['train_sha256']==TRAIN_SHA and meta['train_images']==len(images) and
              meta['forward_count']==len(schedule(images)) and 'predictions_sha256' not in meta and
              len(meta['views_sha256'])==64,folder.name+' training cache identity')
        with np.load(folder/'base_views.npz',allow_pickle=False) as data:
            packed=dict(data)
        check_views(images,packed)
        check(meta['boxes']==len(packed['rows']),folder.name+' training detections')
    if 'predictions_sha256' in meta:
        audit=read(folder/'audit.json')
        check(audit['predictions_sha256']==meta['predictions_sha256'] and len(meta['scores'])==12,
              folder.name+' validation scores')
    if meta['job']['action']=='train':
        expected='iter_'+str(meta['job']['steps'])+'.pth'
        check(meta['checkpoint']==expected and len(meta['checkpoint_sha256'])==64,folder.name+' checkpoint')
    return meta.get('predictions_sha256')


def reconcile(base,complete=False,available=None):
    """A live review sees only archives that existed before it began scoring."""
    check(not (complete and available is not None),'full reconciliation cannot use a partial snapshot')
    plan=read(base/'plan.json')
    ordered=[job['id'] for job in plan['queue']]
    check(len(ordered)==len(set(ordered)),'repeated job names')
    weights=dict(INPUTS)
    records,skipped,comparisons={},[],[]
    previous=None
    interrupted={}
    for j in plan['queue']:
        name=j['id']
        folder=base/name
        if (available is not None and name not in available) or not (folder/'collected.json').exists():
            skipped.append(name)
            continue
        run,done=verify(folder,{})
        if run['state']!='done' and name in plan.get('reviewed',[]):
            check(run['rc']==124 and run['uuid']==UUIDS[run['gpu']] and read(folder/'settings.json')==j,
                  name+' original timeout proof')
            check(previous is None or datetime.fromisoformat(run['started'])>=previous,'overlap on timeout')
            previous=datetime.fromisoformat(run['finished'])
            interrupted[name]=dict(archive=check_archive(base,name,True),rc=124)
            continue
        check(run['state']=='done' and run['rc']==0 and done['job']==j,name+' completion')
        check(run['uuid']==UUIDS[run['gpu']] and run['id']==name,name+' identity')
        if 'uuid' in done:
            check((done['gpu'],done['uuid'])==(run['gpu'],run['uuid']),name+' device')
        start,end=(datetime.fromisoformat(run[k]) for k in ('started','finished'))
        check(0<=(end-start).total_seconds()<=j['minutes']*60+70,name+' time bound')
        gap=None if previous is None else (start-previous).total_seconds()
        check(gap is None or gap>=0,name+' overlapping GPU runs')
        previous=end
        if j['source']=='world':
            check(weights['world']==read(folder/'teacher.json')['info']['checkpoint_sha256'],'teacher source')
        origin,offset=segments(j)
        if offset:
            prior,_=verify_origin(base,j)
            prefix=history(prior,offset)
            check(origin in interrupted and done['continued_from']==origin and done['curve'][:len(prefix)]==prefix
                  and done['update_count_from_iter']==offset and done['input_sha256']==j['train_sha']
                  and done['optimizer_updates']+done['skipped_steps']==j['steps']-offset,'restart proof')
            interrupted[origin].update(continued_by=name,step=offset,checkpoint_sha256=j['train_sha'])
        else:
            check(weights[j['source']]==done['input_sha256'],name+' input hash')
        archive=check_archive(base,name)
        preds=check_data(folder,done)
        if 'checkpoint_sha256' in done:
            weights[name]=done['checkpoint_sha256']
        if j['action']=='infer' and j['profile']=='native' and j['source'] in records:
            original=records[j['source']]['predictions']
            check(preds==original,name+' reload predictions')
            comparisons.append([j['source'],name])
        records[name]=dict(gpu=run['gpu'],source=j['source'],input=done['input_sha256'],gap_s=gap,
                           archive=archive,checkpoint=done.get('checkpoint_sha256'),predictions=preds)
    if 'n90' in records and (base/'reference/audit.json').exists():
        check(records['n90']['predictions']==read(base/'reference/audit.json')['predictions_sha256'],
              'historical 90k predictions changed')
        comparisons.append(['reference','n90'])
    check(not complete or (not skipped and all('continued_by' in x for x in interrupted.values())),
          'some scheduled jobs are missing or incomplete')
    offline={}
    for p in sorted(base.glob('*/audit.json')):
        if (p.parent.name in ordered or p.parent.name=='reference' or
                (available is not None and p.parent.name not in available)):
            continue
        meta=read(p.parent/'done.json')
        h=read(p)['predictions_sha256']
        check(digest(p.parent/'predictions.bbox.json')==h==meta['predictions_sha256'],p.parent.name+' replay')
        offline[p.parent.name]=h
    result=dict(scheduled=len(ordered),validated=len(records),pending=skipped,
                identical_predictions=comparisons,runs=records,offline=offline)
    if interrupted:
        result['interrupted']=interrupted
    save(base/'catalog.json',result)
    print(len(records),'validated GPU archives,',len(offline),'offline sets,',len(skipped),'not yet verified')
    print('identical predictions',comparisons)
    return result


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('base',type=Path)
    cli.add_argument('--complete',action='store_true')
    reconcile(**vars(cli.parse_args()))
