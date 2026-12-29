"""Reproduce the ERP-v2 view ablations from saved detections using CPU only."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import csv
import json
import os
import subprocess
import sys


def probes(first, series):
    for family in ('context', 'tight'):
        for seed in (3407, 3408, 3409):
            tail = '' if seed == 3407 else '_' + str(seed)
            source = 'rb_' + family + tail
            key = 'probe_rb_' + family + '_stages' + tail
            parent = first if family == 'context' and seed == 3407 else series
            yield seed, source, 'yb_' + family + '_band_joint' + tail, parent / key if parent else None


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def inputs(root, first, series):
    files = ['sector_prior.json', 'panorama_images.json']
    if series:
        files += ['ray_model.json', 'scene_style.json', 'edge_scene.json']
    pins = {name: digest(root / name) for name in files}
    releases = Path(__file__).resolve().parents[2] / 'data/four_datasets_merge/releases'
    for name in ('v1/manifests/image_id_map.jsonl', 'v2/manifests/split_rules.json',
                 'v2/annotations/val_novel.json'):
        pins['releases/' + name] = digest(releases / name)

    def verify(folder, seed, expected, artifacts):
        key = folder.name
        data = (folder / 'done.json').read_bytes()
        meta = json.loads(data)
        if (meta['job']['id'] != key or meta['job']['seed'] != seed or
                (expected is not None and meta['input_sha256'] != expected)):
            raise ValueError('Unmatched job, seed or weights in ' + key)
        pins[key + '/done.json'] = sha256(data).hexdigest()
        for name, field in artifacts:
            value = digest(folder / name)
            if field and value != meta[field]:
                raise ValueError('Mismatched hash in ' + key + '/' + name)
            if name == 'audit.json' and json.loads((folder / name).read_bytes()).get(
                    'predictions_sha256') != meta['predictions_sha256']:
                raise ValueError('Mismatched evaluation for ' + key)
            pins[key + '/' + name] = value
        return meta

    pred = ('predictions.bbox.json', 'predictions_sha256')
    window = ('windows.npz', 'windows_sha256')
    for seed, src, ref, probe in probes(first, series):
        info = verify(root / ref, seed, None, [window])
        expected = info['input_sha256']
        verify(root / (src + '_check'), seed, expected, [pred, ('audit.json', None)])
        parents = ['td_' + src + '_confident']
        if probe:
            parents += ['ag_' + src + '_bands', 'sc_' + src + '_boxes']
            meta = verify(probe, seed, expected, [pred, window, ('view_stages.npz', 'view_stages_sha256')])
            if (meta['job']['source'] != src or meta['job']['save'] != 'view_stages' or
                    any(info[k] != meta[k] for k in ('windows_sha256', 'predictions_sha256'))):
                raise ValueError('Probe changed the reference in ' + ref)
        for key in parents:
            verify(root / key, seed, expected, [pred, ('audit.json', None), ('per_gt.npz', None)])
    return pins


def steps(root, first, series, out):
    reserve, support, kept, report = (out / k for k in ('reserve', 'support', 'kept', 'report'))
    yield ('view_kept_study', root, kept)
    yield ('view_kit', root, kept / 'view_kit.zip')
    if series is None:
        return
    for _, _, _, folder in probes(first, series):
        yield ('view_reserve_replay', root, folder, '--out', reserve,
               '--parents', 'student', 'four', 'dual')
    yield ('view_reserve_effects', reserve, '--complete')
    yield ('view_evidence_controls', root, first, series, reserve, support, '--complete')
    yield ('view_evidence_sphere', reserve, support, support / 'sphere', '--complete')
    yield ('view_strata', reserve, kept, report)


def validate_reports(out, full):
    expected = {'kept/kept_results.csv': 42, 'kept/kept_contrasts.csv': 84}
    if full:
        expected.update({'reserve/reserve_results.csv': 90, 'reserve/reserve_contrasts.csv': 18,
                         'support/evidence_results.csv': 54, 'support/evidence_contrasts.csv': 78,
                         'support/sphere/spherical_results.csv': 48,
                         'support/sphere/spherical_contrasts.csv': 30,
                         'report/class_contrasts.csv': 40, 'report/class_results.csv': 300,
                         'report/choice_contrasts.csv': 16})
    for name, count in expected.items():
        with (out / name).open(encoding='utf-8-sig', newline='') as f:
            if sum(1 for _ in csv.DictReader(f)) != count:
                raise ValueError('Incomplete table ' + name)
    return {name: digest(out / name) for name in [*expected, 'kept/view_kit.zip']}


def run(root, out, first=None, series=None, check_only=False):
    if first and not series:
        raise ValueError('--first requires --probes')
    first = first or series
    plan = list(steps(root, first, series, out))
    pins = inputs(root, first, series)
    print('Verified', len(pins), 'input files for', len(plan), 'CPU steps', flush=True)
    if check_only:
        return
    out.mkdir(parents=True, exist_ok=True)
    marker = out / 'study_inputs.json'
    if marker.exists():
        if json.loads(marker.read_bytes()) != pins:
            raise ValueError('Different inputs, select a fresh output directory')
    elif any(out.iterdir()):
        raise ValueError('Expected an empty directory or the same study')
    else:
        with marker.open('x', encoding='utf-8') as f:
            json.dump(pins, f, indent=2, sort_keys=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '-1', 'OMP_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'}
    for n, (name, *args) in enumerate(plan, 1):
        print(f'[{n}/{len(plan)}] {name}', *args, flush=True)
        script = Path(__file__).resolve().with_name(name + '.py')
        subprocess.run([sys.executable, '-Bu', '-X', 'utf8', script, *args], env=env, check=True)
    pins = validate_reports(out, series is not None)
    saved = out / 'study_outputs.json'
    tmp = saved.with_suffix('.partial')
    tmp.write_text(json.dumps(pins, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    tmp.replace(saved)
    print('Verified', len(pins), 'reports and archives', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path, help='original frozen prediction directory')
    cli.add_argument('--out', type=Path, required=True, help='fresh directory or the same study')
    cli.add_argument('--probes', dest='series', type=Path, help='include the full proposal ablations')
    cli.add_argument('--first', type=Path, help='optional separate context 3407 probe directory')
    cli.add_argument('--check-only', action='store_true', help='verify input hashes without writing')
    run(**vars(cli.parse_args()))
