"""Bundle only independent analysis records and experiment documentation, never credentials."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

TOP={'plan.json','review.json','artifacts.json','events.log','jobs.csv','metrics.csv','RUNS.md','RESULTS.md','teacher_audit.json',
     'vocabulary_design.json','vocabulary_gaps.csv','vocabulary_changes.csv','horizon_budget.csv','horizon_replay.csv','nested_screen_focus.csv','nested_screen_base.csv','nested_screen_dense.csv','nested_aligned_base.csv','nested_aligned_dense.csv','nested_aligned_focus.csv','nested_replay.csv','strip_stages.csv','source_view_replay.csv','source_view_effects.csv','source_view_classes.csv','source_screen.csv','source_standard_resize.csv','dataset_geometry.csv','dataset_geometry.json','shared_categories.csv','proposal_recall.csv','summary.csv','methods.json','repeat.csv','classes.csv','diagnostics.csv',
     'teacher_selection.json','teacher_selection_micro.json','micro_audit.json','agreement_micro.csv',
     'quality.json','box_models.json','weight_micro.json','weight_teacher.json','systems.csv','effects.csv','effects.json','warm_systems.csv','warm_effects.csv','warm_effects.json',
     'budget_screen.csv','budget_trial.csv','sector_prior.json','sector_results.csv','sector_size.json','sector_size_results.csv','prior_verify.csv','prior_cpu.csv','cpu_prior_series.csv','cpu_prior_effects.csv','cpu_prior_effects.json','shape_main.csv','shape_controls.csv','shape_seeds.csv',
     'shape_prior_micro.json','shape_prior_teacher.json','cross_model.json','cross_main.csv',
     'cross_transfer.csv','anchor_main.csv','anchor_transfer.csv','anchor_seeds.csv',
     'clip_text.json','clip_text.npy','admission_main.csv','admission_transfer.csv','admission_seeds.csv','admission_continuation.csv','admission_series.csv','admission_effects.csv','admission_effects.json','clip_score.csv','clip_geometry.csv','visual_quality.json','visual_main.csv','visual_transfer.csv','visual_dual.csv','patch_budget.csv','patch_value.json','patch_value_main.csv','patch_value_transfer.csv','crop_exposure.json','strip_pair_focus.csv','strip_pair_base.csv','strip_pair_dense.csv',
     'strip_pair_crop.csv','strip_pair_frames.csv','crop_series.csv','crop_effects.csv','crop_effects.json',
     'return_bag_series.csv','return_bag_effects.csv','return_bag_effects.json','completion.json',
     'completion_results.csv','proxy_coverage.csv','selection_verify.csv','selection_live.csv','direction_series.csv','direction_effects.csv','edge_model.json','edge_single.csv','edge_dual.csv','edge_visual.csv',
     'edge_split.json','edge_split_bytes.json','edge_images.json','edge_validation.csv','edge_validation_subset.csv',
     'edge_geometry.csv','edge_transfer.csv','standard_intervals.csv','standard_effects.csv',
     'edge_scene.json','edge_train_sources.csv','edge_scene_main.csv','edge_scene_transfer.csv','edge_scene_visual.csv',
     'scene_style.json','panorama_images.json','router_results.csv','style_results.csv','router_counts.csv','router_official.csv',
     'router_series.csv','router_effects.csv','router_effects.json','ray_model.json','ray_offsets.csv','ray_holdout.csv',
     'ray_main.csv','ray_transfer.csv','ray_seeds.csv','ray_validation.csv','ray_counts.csv','ray_effects.csv',
     'visual_admission.csv','view_weights.csv','view_weight_effects.csv','angular_sizes.csv','angular_controls.csv','angular_summary.csv','angular_effects.csv','return_series.csv','return_effects.csv','return_effects.json',
     'bag_series.csv','bag_effects.csv','bag_effects.json','view_series.csv','view_effects.csv','view_effects.json','route_control.csv','operating.csv','operating_effects.csv','reliability.csv','versions.json','runtime.csv','study_notes.md','experiments.json',
     'inference.csv','training.csv','slices.csv','plots.svg','agreement.csv','catalog.json','curve.csv','curve.json','impact.csv','mild.csv','mild_effects.json',
     'matched_vocabulary.png','matched_vocabulary.svg','repeat_effects.png','repeat_effects.svg','training_curves.png','training_curves.svg','student_effects.csv','student_effects.svg','student_effects.png'}
TOP.update({'geometry_main.csv','geometry_transfer.csv','geometry_seeds.csv',
            'ray_series.csv','ray_effects.json','calibration_kit.json','score_origin.csv',
            'contour_holdout.csv','contour_model.json','contour_results.csv','contour_train.json',
            'bag_geometry.csv','bag_calibrated_series.csv','bag_calibrated_effects.csv',
            'bag_calibrated_effects.json','scale_complement_main.csv','scale_complement_seeds.csv',
            'scale_complement_series.csv','scale_complement_effects.csv','scale_complement_effects.json'})
TOP.update({'teacher_resolution_main.csv','teacher_resolution_transfer.csv','teacher_resolution_four.csv',
            'visual_scale.csv','small_froc.csv','small_froc_effects.csv','student_tradeoff.csv',
            'student_tradeoff.png','student_tradeoff.svg','resolution_kit.json','resolution_validation.csv'})
TOP.update({'scale_confidence.csv','scale_guard.csv','teacher_confidence.csv',
            'scale_confidence_series.csv','scale_guard_series.csv',
            'scale_confidence_effects.csv','scale_guard_effects.csv',
            'scale_confidence_effects.json','scale_guard_effects.json'})
TOP.update({'pair_kit.json','pair_validation.csv','teacher_series.csv',
            'teacher_matched_series.csv','teacher_matched_effects.csv','teacher_matched_effects.json',
            'student_peers.csv','small_crossings.csv','prediction_sizes.csv',
            'slot_errors.csv','slot_confusions.csv','view_coverage.csv'})
TOP.update({'models_peers_series.csv','models_peers_effects.csv','models_peers_effects.json',
            'models_visual_series.csv','models_visual_effects.csv','models_visual_effects.json',
            'scene_stability.csv','source_stability.csv','source_classes.csv',
            'ring_holdout.csv','ring_gate.json','ring_validation.csv','ring_replay.csv','ring_hits.csv','ring_effects.csv'})
DETAIL={'audit.json','per_gt.npz','proposals.json','proposal_iou.npz','choices.json'}
EXTRA={'done.json','predictions.bbox.json'}
COMPARISON=re.compile(r'[a-z][a-z0-9_]*_vs_[a-z][a-z0-9_]*_(?:scene|image)\.json\Z')
KEY=re.compile(r'[a-z][a-z0-9_]{1,59}\Z')


def allowed(name,folder,keys,include_predictions):
    parts=name.split('/')
    if len(parts)==1:
        return name in TOP
    if len(parts)!=2:
        return False
    key,f=parts
    if key=='comparisons':
        return bool(COMPARISON.fullmatch(f))
    if not KEY.fullmatch(key):
        return False
    if f in DETAIL:
        return True
    if f not in EXTRA or key in keys or key=='reference' or (folder/key/'run.json').exists():
        return False
    return f!='predictions.bbox.json' or include_predictions


def digest(data):
    return sha256(data).hexdigest()


def bundle(root,output,include_predictions):
    if output.exists():
        raise FileExistsError(output)
    plan=(root/'plan.json').read_bytes()
    keys={j['id'] for j in json.loads(plan)['queue']}
    files={}
    with ZipFile(output,'x',compression=ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(list(root.glob('*'))+list(root.glob('*/*'))):
            name=p.relative_to(root).as_posix()
            if not allowed(name,root,keys,include_predictions) or not p.is_file() or p.is_symlink():
                continue
            if not p.resolve().is_relative_to(root.resolve()):
                raise ValueError('external file')
            raw=plan if name=='plan.json' else p.read_bytes()
            z.writestr(name,raw)
            files[name]=digest(raw)
        z.writestr('index.json',json.dumps(files,sort_keys=True)+'\n')
    print(len(files),'documents',output.stat().st_size,'bytes')


def install(root,package,include_predictions):
    if root.resolve()!=Path('/home/longdonghai/ERP-OVDET')/root.name or not root.name.startswith('erp_tiny_'):
        raise ValueError('only install within the linked in122 run directory')
    with ZipFile(package) as z:
        files=json.loads(z.read('index.json'))
        if set(z.namelist())!=set(files)|{'index.json'} or len(z.namelist())!=len(files)+1:
            raise ValueError('unindexed files')
        if sum(f.file_size for f in z.infolist())>2500*1024**2 or max(f.file_size for f in z.infolist())>64*1024**2:
            raise ValueError('unexpected file size')
        keys={j['id'] for j in json.loads(z.read('plan.json'))['queue']}
        for k,h in files.items():
            dst=root/k
            if (not allowed(k,root,keys,include_predictions) or not dst.resolve().is_relative_to(root.resolve())
                    or dst.is_symlink() or dst.parent.is_symlink() and dst.parent!=root or digest(z.read(k))!=h):
                raise ValueError('unsafe or mismatched member '+k)
            if dst.name in EXTRA and dst.exists() and digest(dst.read_bytes())!=h:
                raise ValueError('refuse to replace predictions')
        for k,h in files.items():
            dst=root/k
            if not dst.exists() or digest(dst.read_bytes())!=h:
                dst.parent.mkdir(exist_ok=True)
                tmp=dst.with_name(dst.name+'.pending')
                with tmp.open('xb') as f:
                    f.write(z.read(k))
                tmp.replace(dst)
            if digest(dst.read_bytes())!=h:
                raise ValueError('failed readback '+k)
    print(len(files),'analysis files matched on disk')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=('bundle','install'))
    parser.add_argument('root',type=Path)
    parser.add_argument('file',type=Path)
    parser.add_argument('--predictions',action='store_true')
    args=parser.parse_args()
    (bundle if args.action=='bundle' else install)(args.root,args.file,args.predictions)
