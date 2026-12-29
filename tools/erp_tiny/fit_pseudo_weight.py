"""Validate pseudo-label reliability on held-out Base classes and scenes, then freeze it."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

try:
    from .fit_quality import training_records, labels, log_loss, weight_by_class
    from .pseudo_weight import (DEPTHS, FIELDS, TARGETS, MODES, TRAIN_SHA,
                                adjust, assign, estimate, examples, sigmoid, weights)
    from .scene import TRAIN
except ImportError:
    from fit_quality import training_records, labels, log_loss, weight_by_class
    from pseudo_weight import (DEPTHS, FIELDS, TARGETS, MODES, TRAIN_SHA,
                               adjust, assign, estimate, examples, sigmoid, weights)
    from scene import TRAIN


def read(p):
    return json.loads(p.read_bytes())


def matched(data, pos, gt, novel):
    """A larger or higher-scoring teacher box can consume the same human label."""
    if len(np.unique(pos)) != len(pos):
        raise ValueError('repeated row')
    groups = defaultdict(list)
    for i, a in enumerate(data['annotations']):
        if a['category_id'] in novel or a['score'] < (.18 if len(set(a['views'])) >= 2 else .35):
            continue
        x, y, w, h = a['bbox']
        groups[a['image_id']].append([i, a['category_id'], a['score'], x, y, x+w, y+h])
    y = np.full((len(data['annotations']), 2), np.nan)
    for img, rows in groups.items():
        if img not in gt:
            continue
        raw = np.asarray(sorted(rows, key=lambda r: -r[2]), float)
        actual = labels(raw[:, 1:], np.asarray(gt[img], float))
        y[raw[:, 0].astype(int)] = np.column_stack([actual[:, 0], actual.mean(1)])
    if not np.isfinite(y[pos]).all():
        raise ValueError('unmatched Base assignment input')
    return y[pos]


def learn(x, y, category):
    if (x.shape != (len(y), len(FIELDS)) or len(category) != len(y)
            or y.shape != (len(x), 2) or not len(x) or np.any(x[:, 0] != 1.)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.all((y >= 0) & (y <= 1))):
        raise ValueError('invalid box examples')
    w = weight_by_class(category)
    mean, scale = x.mean(0), np.maximum(x.std(0), .05)
    mean[0], scale[0] = 0., 1.
    normalized = (x-mean)/scale
    output = {}
    for label, target in zip(TARGETS, y.T):
        if np.ptp(target) == 0:
            raise ValueError('degenerate target')
        output[label] = {}
        for depth, n in DEPTHS.items():
            a = normalized[:, :n]
            penalty = np.full(n, 24.)
            penalty[0] = 0.
            def objective(b):
                z = a @ b
                return (w @ log_loss(z, target)+.5*(penalty*b) @ b,
                        a.T @ (w*(sigmoid(z)-target))+penalty*b)
            fit = minimize(objective, np.zeros(n), method='L-BFGS-B', jac=True,
                           options={'maxiter': 200, 'ftol': 1e-13, 'gtol': 1e-6})
            if not fit.success or not np.isfinite(fit.x).all():
                raise ArithmeticError('unconverged pseudo-label calibration')
            beta = np.zeros(len(FIELDS))
            beta[:n] = fit.x/scale[:n]
            beta[0] -= mean @ beta
            output[label][depth] = beta.round(10).tolist()
    return output


def validation(x, y, cat, side, held):
    """Predict each held scene using a fit that also excludes the target category fold."""
    if not 0 < held.sum() < len(x):
        raise ValueError('invalid scene holdout')
    z = {(target, field): np.full(len(x), np.nan) for target in TARGETS for field in DEPTHS}
    folds = []
    for fold in range(5):
        test = held & (cat % 5 == fold)
        train = ~held & (cat % 5 != fold)
        if not test.any() or np.intersect1d(cat[train], cat[test]).size:
            raise ValueError('category split')
        folds.append(dict(fold=fold, training=int(train.sum()), held=int(test.sum()),
                          excluded=sorted(map(int, np.unique(cat[test])))))
        model = learn(x[train], y[train], cat[train])
        for key, value in z.items():
            value[test] = x[test] @ np.asarray(model[key[0]][key[1]])
    if not all(np.isfinite(v[held]).all() and np.isnan(v[~held]).all() for v in z.values()):
        raise ValueError('validation coverage')
    result = {}
    for group, mask in [('lt32', held), ('lt16', held & (side < 16)), ('u8', held & (side < 8))]:
        if not mask.any():
            continue
        reg = x[mask, 2]
        metrics = {}
        for label, col in zip(TARGETS, y.T):
            t = col[mask]
            def measure(w):
                return dict(reg=float(np.average(t, weights=w)), cls=float(np.average(t, weights=np.sqrt(w))))
            baseline = measure(reg)
            current = {}
            for k in DEPTHS:
                p = z[(label, k)][mask]
                current[k] = dict(log_loss=float(log_loss(p, t).mean()), brier=float(np.mean((sigmoid(p)-t)**2)))
                r = p-z[(label, 'score')][mask]
                for label_key, scramble in [('adjusted', False), ('shuffled', True)]:
                    current[k][label_key] = measure(adjust(reg, r, cat[mask], side[mask], scramble))
            metrics[label] = dict(rate=float(t.mean()), baseline=baseline, methods=current)
        result[group] = dict(n=int(mask.sum()), categories=int(len(np.unique(cat[mask]))), metrics=metrics)
    return dict(folds=folds, groups=result)


def train(folder, source):
    if source not in ('teacher', 'micro'):
        raise ValueError('training split teacher required')
    teacher = folder/source/'teacher.json'
    raw = teacher.read_bytes()
    digest = sha256(raw).hexdigest()
    data = json.loads(raw)
    if (read(teacher.parent/'done.json')['teacher_sha256'] != digest
            or data['info']['train_sha256'] != TRAIN_SHA or data['info']['role'] != 'training_only'
            or data['images'] != read(TRAIN)['images'] or data['categories'] != read(TRAIN)['categories']):
        raise ValueError('bad teacher lineage')
    groups, novel, gt = training_records()
    idx, image, cat, side, x = examples(data)
    keep = ~np.isin(cat, novel) & np.isin(image, list(gt))
    pos, ids, cat, side, x = (v[keep] for v in (idx, image, cat, side, x))
    y = matched(data, pos, gt, novel)
    held = np.array([groups[k] for k in ids], bool)
    if (set(cat).intersection(novel) or len(np.unique(cat)) < 20 or len(pos) < 2000
            or set(ids[held]).intersection(ids[~held])):
        raise ValueError('insufficient or contaminated training data')
    scores = validation(x, y, cat, side, held)
    coef = learn(x, y, cat)
    table = dict(teacher_sha256=digest, train_sha256=TRAIN_SHA, novel=novel, fields=list(FIELDS),
                 coef=coef, rows=len(x), classes=int(len(np.unique(cat))), images=int(len(np.unique(ids))),
                 held_images=int(len(np.unique(ids[held]))), diagnostic=scores, mode_stats={})
    for mode in sorted(MODES):
        _, stats = assign(data, table, mode, novel)
        table['mode_stats'][mode] = stats
    dst = folder/('weight_'+source+'.json')
    raw = (json.dumps(table, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    if dst.exists() and dst.read_bytes() != raw:
        raise FileExistsError('use a clean folder to test a different calibration')
    if not dst.exists():
        with dst.open('xb') as f:
            f.write(raw)
    sha = sha256(raw).hexdigest()
    _, test = weights(teacher, dst, 'views', novel, sha)
    if test != table['mode_stats']['views']:
        raise ValueError('unrepeatable scoring')
    print(source, sha, len(x), 'Base examples', test['changed'], 'Novel weights changed')
    for label, metrics in scores['groups']['lt32']['metrics'].items():
        print(label, {k: tuple(round(v, 6) for v in (m['log_loss'],m['adjusted']['reg'],m['shuffled']['reg']))
                      for k,m in metrics['methods'].items()})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--source', choices=['teacher', 'micro'], required=True)
    train(**vars(cli.parse_args()))
