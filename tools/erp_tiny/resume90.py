"""Continue a timed-out 90k run in a new folder, using a pinned full checkpoint."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

try:
    from .gate import validate_job
except ImportError:
    from gate import validate_job


def read(path):
    return json.loads(path.read_bytes())


def require(test, message):
    if not test:
        raise ValueError(message)


def segments(job):
    if 'train_sha' not in job:
        return job['id'], 0
    found = re.fullmatch(r'(f_dense(?:_focus)?|f_micro_focus|f_focus)_at([1-8]0000)', job['id'])
    require(found and re.fullmatch('[a-f0-9]{64}', job['train_sha']), 'invalid restart identity')
    name, step = found.groups()
    require(job['config'] == 'fresh_' + name[2:] and job['steps'] == 90000
            and job['source'] == 'soco' and job['action'] == 'train', 'invalid restart schedule')
    return name, int(step)


def history(folder, until):
    log, = folder.glob('*/vis_data/scalars.json')
    entries = []
    for line in log.read_bytes().splitlines():
        if b'Novel/bbox_mAP' not in line:
            continue
        row = json.loads(line)
        step = row['step']
        if step > until:
            break
        scores = {k: float(v) for k, v in row.items() if '/bbox_mAP' in k}
        require(len(scores) == 12 and step == (len(entries)+1)*10000, 'missing previous evaluation')
        raw = gzip.decompress((folder / 'curve' / f'iter_{step}.bbox.json.gz').read_bytes())
        entries.append(dict(step=step, scores=scores, predictions_sha256=sha256(raw).hexdigest()))
        if step == until:
            break
    require(until > 0 and until == len(entries)*10000, 'incomplete validation prefix')
    return entries


def verify_origin(base, job):
    name, step = segments(job)
    require(step > 0, 'restart only')
    origin = base / name
    old = read(origin / 'settings.json')
    allowed = {'id', 'minutes', 'description', 'train_sha'}
    require(name == old['id'] and 'train_sha' not in old and
            all(old.get(k) == job.get(k) for k in (old.keys() | job.keys()) - allowed),
            'mismatched previous training arguments')
    run = read(origin / 'run.json')
    require(run['id'] == name and
            sha256((origin / 'settings.json').read_bytes()).hexdigest() == run['settings_sha'],
            'previous run identity')
    result = read(origin / 'exit.json')
    require(result['state'] == 'failed' and result['rc'] == 124 and not (origin/'done.json').exists(),
            'only a verified time limit may be resumed')
    return origin, step


def configure(cfg, job, folder):
    origin, step = verify_origin(folder.parent, job)
    path = origin / f'iter_{step}.pth'
    require(path.is_file() and not path.is_symlink() and path.resolve().parent == origin.resolve()
            and path.stat().st_size > 10**8, 'invalid previous checkpoint')
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    require(digest.hexdigest() == job['train_sha'], 'restart weight hash')
    history(origin, step)
    cfg.resume = True
    cfg.load_from = str(path)
    # Older CheckpointHook metadata can contain absolute paths in the first folder.
    # Keep the previous checkpoints intact, including the selected one.
    cfg.default_hooks.checkpoint.update(max_keep_ckpts=-1, save_best=None)


def revised(plan, base, name, step, digest, minutes):
    """Construct one new job only after the original proof has been collected."""
    require(name in ('f_dense', 'f_dense_focus', 'f_micro_focus', 'f_focus') and type(step) is int, 'unexpected parent')
    jobs = plan['queue']
    index, = [i for i, j in enumerate(jobs) if j['id'] == name]
    require((base/name/'collected.json').is_file(), 'collect original proof first')
    require(all(not (base/j['id']/'run.json').exists() for j in jobs[index+1:]), 'later jobs already ran')
    restart = dict(jobs[index], id=f'{name}_at{step}', train_sha=digest, minutes=minutes,
                   description=f'{name} 时间到限，从第 {step} 步恢复优化器与学习率')
    validate_job(restart)
    folder, _ = verify_origin(base, restart)
    require(read(folder/'settings.json') == jobs[index], 'changed source plan')
    history(folder, step)
    require(all(j['id'] != restart['id'] for j in jobs) and not (base/restart['id']).exists(),
            'duplicate restart')
    queue = jobs[:index+1] + [restart]
    queue.extend(dict(j, source=restart['id']) if j['source'] == name else j for j in jobs[index+1:])
    return dict(plan, queue=queue, reviewed=sorted(set(plan.get('reviewed', [])) | {name}))
