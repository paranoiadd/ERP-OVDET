"""Separate the teacher that selects a training window from the one that labels its RoIs."""
from hashlib import sha256
from pathlib import Path
import json

ORIGINAL = '714c4448d3fc994f06e4abf15ef249722fe5e5ad728d6d61b70eb4c277ab9ce5'
# Entries are (target bank, crop bank). All other training options remain unchanged.
SOURCES = {
    'focus': ('original', 'original'),
    'dense_target_only': ('dense', 'original'),
    'dense_window_only': ('original', 'dense'),
    'dense_focus': ('dense', 'dense'),
}
CROSSED = ('dense_target_only', 'dense_window_only')


def choose(config, original, dense):
    if config not in CROSSED or str(original) == str(dense):
        raise ValueError('expected two distinct teacher sources for a crossed control')
    files = {'original': original, 'dense': dense}
    return tuple(files[k] for k in SOURCES[config])


def expected(config, dense_sha):
    if dense_sha == ORIGINAL or len(dense_sha) != 64:
        raise ValueError('invalid dense teacher hash')
    identities = dict(original=ORIGINAL, dense=dense_sha)
    target, window = SOURCES[config]
    return dict(supervision_sha256=identities[target], window_sha256=identities[window])


def verify(config, cfg, base):
    """Read the resolved train pipeline, independently of the code that assigned the paths."""
    if config not in CROSSED:
        raise ValueError('not a crossed control')
    target = Path(cfg.model.world_file)
    pipeline = cfg.train_dataloader.dataset.datasets[0].pipeline
    window, = (step for step in pipeline if step['type'] == 'ErpSmallWindow')
    if (window['region'] != 'focus' or not window['cyclic'] or tuple(window['zooms']) != (2, 3)
            or window['prob'] not in (.5, 1.) or tuple(window['novel_ids']) != tuple(cfg.novel_ids)):
        raise ValueError('changed crop policy')
    teacher = Path(base) / 'teacher'
    meta = json.loads((teacher / 'done.json').read_bytes())
    if (meta['images'] != 2865 or meta['job']['profile'] != 'belt3'
            or json.loads((teacher / 'teacher.json').read_bytes())['info']['source_sha256'] != ORIGINAL):
        raise ValueError('wrong teacher parent or split')
    values = dict(supervision_sha256=sha256(target.read_bytes()).hexdigest(),
                  window_sha256=sha256(Path(window['world_file']).read_bytes()).hexdigest())
    if values != expected(config, meta['teacher_sha256']):
        raise ValueError('cropping and supervision sources disagree with the ablation')
    return values
