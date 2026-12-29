"""Create and re-read an offline, checksummed ERP ablation bundle without data, logs or account files."""
from argparse import ArgumentParser
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

try:
    from .audit import check, read
    from .evidence import COMPARISON, KEY, TOP
    from .prepare import ROOT, manifest
except ImportError:
    from audit import check, read
    from evidence import COMPARISON, KEY, TOP
    from prepare import ROOT, manifest


CONFIG = Path('configs/baron/ov_erp/tiny')
SOURCES = Path('tools/erp_tiny')
ALLOWED = ('*.py','*.json','*.md')
REQUIRED = ('jobs.csv','RUNS.md','runtime.csv','catalog.json','versions.json','artifacts.json',
            'ray_series.csv','ray_effects.csv','bag_geometry.csv','scale_complement_main.csv',
            'box_models.json','sector_prior.json','quality.json','calibration_kit.zip','calibration_kit.json',
            'resolution_kit.json','resolution_kit.zip','resolution_validation.csv','teacher_resolution_main.csv',
            'teacher_resolution_transfer.csv','teacher_resolution_four.csv','student_tradeoff.csv',
            'student_tradeoff.png','small_froc.csv','small_froc_effects.csv','visual_scale.csv',
            'scale_confidence.csv','scale_confidence_effects.csv','scale_guard.csv','scale_guard_effects.csv',
            'teacher_confidence.csv','standard_effects.csv','angular_summary.csv','angular_effects.csv',
            'pair_kit.json','pair_kit.zip','pair_validation.csv','teacher_series.csv','teacher_matched_series.csv',
            'teacher_matched_effects.csv','small_crossings.csv','prediction_sizes.csv','student_peers.csv',
            'slot_errors.csv','slot_confusions.csv','view_coverage.csv','models_peers_series.csv',
            'models_peers_effects.csv','models_visual_series.csv','models_visual_effects.csv',
            'scene_stability.csv','source_stability.csv','source_classes.csv',
            'ring_holdout.csv','ring_gate.json','ring_validation.csv','ring_replay.csv','ring_hits.csv','ring_effects.csv')


def hashes(b):
    return sha256(b).hexdigest()


def training_inputs():
    """Walk the local, literal MMEngine config chain. External mmdet:: entries require the installed package."""
    pending = [ROOT/'configs/baron/ov_erp/transfer/world_full.py']
    seen = set()
    while pending:
        p = pending.pop()
        if p in seen:
            continue
        check(p.suffix=='.py' and p.resolve().is_relative_to((ROOT/'configs').resolve()) and
              not p.is_symlink(),'unapproved config')
        seen.add(p)
        yield p
        for node in ast.parse(p.read_text(encoding='utf-8')).body:
            if isinstance(node,ast.Assign) and any(isinstance(k,ast.Name) and k.id=='_base_' for k in node.targets):
                value = ast.literal_eval(node.value)
                for base in [value] if isinstance(value,str) else value:
                    if not base.startswith('mmdet::'):
                        pending.append((p.parent/base).absolute().resolve())
    for module in ('methods/baron/baron_kd','methods/baron/erp_pseudo_kd','methods/baron/erp_regions',
                   'methods/baron/erp_clip','methods/baron/erp_world','models/detectors/two_stage',
                   'models/detectors/erp_transfer','models/losses/erp_partial_ce',
                   'models/roi_heads/baron_bbox_heads/erp_bbox_head','models/vlms/clip/text_encoder'):
        yield ROOT/'ovdet'/(module+'.py')


def selected(root):
    for directory,patterns in ((SOURCES,('*.py',)),(CONFIG,ALLOWED),(Path('tests'),('test_erp_tiny*.py',))):
        for pattern in patterns:
            for f in sorted((ROOT/directory).glob(pattern)):
                if not f.name.startswith('.') and f.name!='ops_local.py':
                    yield f
    yield from training_inputs()
    for s in ('configs/baron/ov_erp/transfer/RESULTS.md',
              'ovdet/methods/baron/baron_base.py','tools/cache_erp_world_eval.py',
              'tools/build_erp_world_teacher.py','tools/build_erp_v2_pseudo_boxes.py'):
        yield ROOT/s
    for f in sorted(TOP|{'calibration_kit.zip','resolution_kit.zip','pair_kit.zip'}):
        if (root/f).is_file() and not f.endswith('.log'):
            yield root/f
    for p in sorted((root/'comparisons').glob('*.json')):
        if COMPARISON.fullmatch(p.name):
            yield p
    for p in sorted(root.glob('*/audit.json')):
        if KEY.fullmatch(p.parent.name):
            yield p
    for name in ('f_dense','f_dense_focus','f_focus','r_frames_fixed3','v_focus_band_joint'):
        yield root/name/'done.json'
    index = read(root/'versions.json')
    for h in sorted({v for a in index.values() for v in a.values()}):
        check(re.fullmatch('[0-9a-f]{64}',h) is not None,'malformed historical hash')
        p = root/'versions'/(h+'.py')
        check(hashes(p.read_bytes())==h,'wrong historical file')
        yield p


def check_name(name):
    parts = name.split('/')
    if (any(q in ('','.','..') or q.startswith('.') or q!=q.rstrip('. ') for q in parts)
            or re.search(r'[\x00-\x1f]',name) or name.lower().endswith(('.key','.pem','.pth','.pt','.log')) or '\\' in name or ':' in name
            or any(k in name.lower() for k in ('ops_local','password','credential','private_key',
                                                'login_token','id_rsa','predictions.bbox','local_helpers'))):
        raise ValueError('unapproved archive path '+name)


def portable_text(name,raw):
    """Keep the full workspace untouched and label links to intentionally omitted files."""
    if name.endswith('/RUNS.md'):
        pattern = r'\[([^\]\n]+)\]\((?:events|[A-Za-z0-9_-]+/console)\.log\)'
        note = '本包省略原始日志。完整工作目录可按任务名查阅对应的 console.log 和根目录的 events.log。'
    elif name==(CONFIG/'DESIGN.md').as_posix():
        pattern = r'\[([^\]\n]+)\]\((?:\.\./)+data/four_datasets_merge/releases/v2/manifests/split_rules\.json\)'
        note = '数据集未打包。划分清单见原项目 data/four_datasets_merge/releases/v2/manifests/split_rules.json。'
    else:
        return raw
    text,n = re.subn(pattern,r'\1',raw.decode('utf-8'))
    if n:
        text = text.replace('\n','\n\n> '+note+'\n',1)
    return text.encode('utf-8')


def add(z,name,raw):
    check_name(name)
    check(name not in z.namelist() and len(raw)<64*1024**2,'duplicate or oversized file '+name)
    item = ZipInfo(name,(2026,12,21,0,0,0))
    item.compress_type = ZIP_DEFLATED
    item.external_attr = 0o100644<<16
    z.writestr(item,raw)


def verify(path):
    with ZipFile(path) as z:
        refs = json.loads(z.read('ERP_RELEASE.json'))
        entries = refs['files']
        check(len(z.namelist())==len(entries)+1 and set(z.namelist())==set(entries)|{'ERP_RELEASE.json'},
              'unexpected files')
        for name,h in entries.items():
            check_name(name)
            check(hashes(z.read(name))==h,'archive mismatch '+name)
        if 'entry' in refs:
            check(refs['entry'] in entries,'missing report')
        d = refs['experiment']+'/'
        for k in REQUIRED:
            check(d+k in entries,'missing evidence '+k)
        for rel,h in refs['runtime'].items():
            check(entries[rel]==h,'runtime not bundled')
        index = json.loads(z.read(d+'versions.json'))
        for h in {v for a in index.values() for v in a.values()}:
            check(entries[d+'versions/'+h+'.py']==h,'no archived runtime')
        for stem in ('calibration_kit','resolution_kit','pair_kit'):
            kit = json.loads(z.read(d+stem+'.json'))
            check(entries[d+stem+'.zip']==kit['sha256'],'unexpected deployment package')
        return len(entries)


def completeness(root):
    def records(name):
        with (root/name).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    kit = read(root/'resolution_kit.json')
    report = records('resolution_validation.csv')
    check(len(report)==len(set(r['job'] for r in report))==15 and
          all(r['kit']==kit['sha256'] and int(r['images'])==1228 and float(r['max_score_error'])<1.e-10 and
              float(r['max_pixel_error'])<1.e-7 and
              r['reference']==read(root/r['job']/'audit.json')['predictions_sha256'] for r in report),
          'incomplete CLI checks')
    pair = read(root/'pair_kit.json')
    validations = records('pair_validation.csv')
    check(len(validations)==len({r['job'] for r in validations})==9 and
          all(r['kit']==pair['sha256'] and int(r['images'])==1228 and float(r['max_score_error'])<1.e-10 and
              float(r['max_pixel_error'])<1.e-7 and
              r['reference']==read(root/r['job']/'audit.json')['predictions_sha256'] for r in validations),
          'partial pair verification')
    check(len(records('teacher_matched_series.csv'))==54 and len(records('student_peers.csv'))==24,
          'incomplete seed or ensemble table')
    for label,panel in (('teacher_series','cases'),('scale_confidence','cases'),('scale_guard','cases'),('teacher_confidence','modes')):
        cfg = read(ROOT/CONFIG/(label+'.json'))
        expected = len(cfg.get('arms',cfg.get('families')))*len(cfg.get('seeds',[0]))*len(cfg[panel])
        items = records(label+'.csv')
        check(len(items)==len({r['job'] for r in items})==expected and
              all(r['output']==read(root/r['job']/'audit.json')['predictions_sha256'] for r in items),
              'unverified ablations '+label)
    check(len(records('models_peers_series.csv'))==27 and len(records('models_visual_series.csv'))==18,
          'incomplete supplementary measurements')
    ring_sha = hashes((root/'ring_gate.json').read_bytes())
    plan = read(ROOT/CONFIG/'ring_gate.json')
    gates = records('ring_replay.csv')
    trace = records('ring_validation.csv')
    check(len(gates)==len({(r['mode'],r['seed'])for r in gates})==9 and
          len(trace)==len(set(r['job']for r in trace))==6 and ring_sha==plan['gate_sha256'] and
          {r['job'] for r in gates if r['mode']!='linear'}=={r['job'] for r in trace} and
          all(r['gate']==ring_sha and r['predictions_sha256']==read(root/r['job']/'audit.json')['predictions_sha256']
              for r in gates) and all(r['gate']==ring_sha and int(r['images'])==1228 and
              float(r['max_score_error'])<1.e-10 and float(r['max_pixel_error'])<1.e-7 and
              r['reference']==read(root/r['job']/'audit.json')['predictions_sha256'] for r in trace),
          'incomplete texture-gate experiment')
    intervals = records('scene_stability.csv')
    source = records('source_stability.csv')
    details = records('source_classes.csv')
    check(len(intervals)==24 and len(source)==162 and
          all(int(r['draws'])==2000 and float(r['low'])<=float(r['high']) for r in intervals),
          'missing sensitivity checks')
    for item in source:
        if item['metric']!='AP50_s':
            continue
        rows = [r for r in details if (r['arm'],r['subset'])==(item['arm'],item['subset'])]
        check(len(rows)==len({r['category_id'] for r in rows})==int(item['classes']) and
            sum(int(r['targets']) for r in rows)==int(item['small']) and
            abs(sum(float(r['AP50_s']) for r in rows)/len(rows)-float(item['value']))<1e-8,
            'inconsistent source categories')
    slots = {(r['job'],r['group']):int(r['no_overlap25']) for r in records('slot_errors.csv')}
    coverage = records('view_coverage.csv')
    check(len(coverage)==522 and all(slots.get((r['job'],r['group']))==int(r['no_output25'])
        for r in coverage),'inconsistent missed detections')
    visual = read(ROOT/CONFIG/'visual_scales.json')['panels']['scale']
    check({(r['job'],r['method']) for r in records('visual_scale.csv')}==
          {(j,m) for j in visual['jobs'] for m in visual['methods']},'unfinished visual analysis')
    froc = read(ROOT/CONFIG/'small_froc.json')
    check(len(records('small_froc.csv'))==7*(len(froc['jobs'])+len(froc['seeds'])) and
          len(records('small_froc_effects.csv'))==7*(len(froc['pairs'])+len(froc['meanPairs'])),
          'partial FROC analysis')
    for name,summary,per_pair in [('solid_angle','angular_effects.csv',12),
                                  ('standard_effects','standard_effects.csv',3)]:
        cfg = read(ROOT/CONFIG/(name+'.json'))
        expected = {(a,b) for a,b in cfg['pairs']}
        observed = records(summary)
        check(len(observed)==len(expected)*per_pair and
              {(r['reference'],r['candidate']) for r in observed}==expected,'missing contrasts '+name)
        if name=='solid_angle':
            angular = records('angular_summary.csv')
            check(len(angular)==len(cfg['jobs'])*4 and {r['job'] for r in angular}==set(cfg['jobs']),
                  'missing angular evaluations')


def run(root,output):
    root = root.resolve()
    check(root.parent==(ROOT/'work_dirs').resolve() and re.fullmatch('erp_tiny_[0-9_]+',root.name),
          'unexpected experiment directory')
    check(output.suffix=='.zip' and not output.exists(),'choose a new zip path')
    catalog = read(root/'catalog.json')
    check(catalog['scheduled']==catalog['validated']==len(read(root/'plan.json')['queue']) and
          not catalog['pending'],'unfinished detector queue')
    completeness(root)
    refs = dict(experiment=root.relative_to(ROOT.resolve()).as_posix(),runtime=manifest(),
                detector_jobs=catalog['validated'],entry=(CONFIG/'FINAL_RESULTS.md').as_posix(),
                scope='Overlay for ERP-OVDET. No datasets, detector checkpoints, accounts or raw detections.',
                files={},original_documents={})
    with ZipFile(output,'x') as z:
        for f in selected(root):
            check(not f.is_symlink() and f.is_file() and f.resolve().is_relative_to(ROOT.resolve()),
                  'external dependency '+f.name)
            key = f.relative_to(ROOT).as_posix()
            original = f.read_bytes()
            raw = portable_text(key,original)
            if raw!=original:
                refs['original_documents'][key] = hashes(original)
            add(z,key,raw)
            refs['files'][key] = hashes(raw)
        add(z,'ERP_RELEASE.json',(json.dumps(refs,indent=1,sort_keys=True)+'\n').encode())
    count = verify(output)
    print(json.dumps(dict(path=str(output),files=count,bytes=output.stat().st_size,
                          sha256=hashes(output.read_bytes()))))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--output',type=Path,required=True)
    run(**vars(cli.parse_args()))
