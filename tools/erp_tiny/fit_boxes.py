"""Learn bounded coordinate votes from reciprocally supported Base boxes on train_base."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .base_views import manifest, unpack
    from .box_vote import COLUMNS, ENDS, load_models, displacement, correction, support
    from .consensus import pairs
    from .fit_quality import RULES_SHA, training_records, weight_by_class
    from .quality import REFERENCE, vote
    from .scene import TRAIN_SHA
except ImportError:
    from base_views import manifest, unpack
    from box_vote import COLUMNS, ENDS, load_models, displacement, correction, support
    from consensus import pairs
    from fit_quality import RULES_SHA, training_records, weight_by_class
    from quality import REFERENCE, vote
    from scene import TRAIN_SHA

PENALTY = 1.


def matched(det, truth, terms):
    gt = np.insert(np.asarray(truth, float), 1, 1., axis=1)
    i, j = pairs(det, gt)
    use = terms[2][i].sum(1) > 0
    i, j = i[use], j[use]
    return i, displacement(det[i, 2:], gt[j, 2:])


def fit(terms, target, labels, depth):
    x, d, scale, _ = terms
    if (depth not in ENDS.values() or target.shape != (len(labels), 2, 2)
            or not np.isfinite(target).all() or not len(target)):
        raise ValueError('invalid localization targets')
    # Each pair of rows is one horizontal and one vertical equation for the
    # same coefficient vector. The weights shrink toward equal box averaging.
    design = np.einsum('nvap,nvca,nv->ncap', x[..., :depth], d, scale)
    prior = np.zeros(depth)
    prior[0] = .5
    w = np.repeat(weight_by_class(labels), 2)
    beta = np.zeros((2, len(COLUMNS)))
    for k in range(2):
        a = design[:, k].reshape(-1, depth)
        b = target[:, k].reshape(-1)
        beta[k, :depth] = np.linalg.solve((a.T*w) @ a + PENALTY*np.eye(depth),
                                          (a.T*w) @ b + PENALTY*prior)
    return beta


def gather(base):
    folder = base/'base_views'
    meta = json.loads((folder/'done.json').read_bytes())
    cache = folder/'base_views.npz'
    digest = sha256(cache.read_bytes()).hexdigest()
    if (meta['views_sha256'] != digest or meta['input_sha256'] != REFERENCE or
            meta['train_sha256'] != TRAIN_SHA or meta['job']['profile'] != 'base_views'):
        raise ValueError('invalid student input')
    with np.load(cache, allow_pickle=False) as z:
        packed = dict(z)
    groups, excluded, gt = training_records()
    arrays = []
    for im, views, raw in unpack(manifest(), packed):
        key, w, h = im['id'], im['width'], im['height']
        if key not in gt or len(views) == 1:
            continue
        det = vote(raw, views, w, h)
        terms = support(det, raw, views, w, h)
        idx, target = matched(det, gt[key], terms)
        if not len(idx):
            continue
        arrays.append((*[a[idx] for a in terms], target, det[idx, 0].astype(int),
                       np.full(len(idx), groups[key])))
    *terms, target, classes, held = map(np.concatenate, zip(*arrays))
    if (set(excluded).intersection(classes) or len(target) < 100 or not held.any()
            or held.all() or not np.isfinite(target).all()):
        raise ValueError('contaminated or insufficient samples')
    info = dict(images=len(arrays), examples=len(target), classes=sorted(map(int,set(classes))),
                held=int(held.sum()), views_sha256=digest, excluded_ids=excluded)
    return terms, target, classes, held, info


def learn(base):
    terms, y, classes, held, info = gather(base)
    def error(residual):
        return np.sqrt(np.mean(residual**2, axis=(0,2))).round(10).tolist()
    train = [a[~held] for a in terms]
    test = [a[held] for a in terms]
    errors = dict(original=error(y[held]), pixel=error(correction(test, None)-y[held]))
    models = {}
    for key, depth in ENDS.items():
        coef = fit(train, y[~held], classes[~held], depth)
        errors[key] = error(correction(test, coef) - y[held])
        models[key] = fit(terms, y, classes, depth).round(10).tolist()
    code = {f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in
            ('fit_boxes.py', 'box_vote.py', 'quality.py', 'fit_quality.py', 'base_views.py',
             'fusion.py', 'consensus.py', 'geometry.py', 'stability.py', 'size_policy.py')}
    data = dict(info, train_sha256=TRAIN_SHA, reference_sha256=REFERENCE, rules_sha256=RULES_SHA,
                columns=list(COLUMNS), models=models, code=code, held_rmse=errors, penalty=PENALTY)
    path = base/'box_models.json'
    if not path.exists():
        with path.open('x', encoding='utf8', newline='\n') as f:
            f.write(json.dumps(data, separators=(',', ':'), allow_nan=False)+'\n')
    saved, digest = load_models(path)
    record = json.loads(path.read_bytes())
    for name, val in data.items():
        if name not in ('models', 'held_rmse') and val != record[name]:
            raise ValueError('saved metadata mismatch: '+name)
    for k, v in models.items():
        np.testing.assert_allclose(saved[k], v, rtol=0., atol=1.e-8)
    for k, v in errors.items():
        np.testing.assert_allclose(record['held_rmse'][k], v, rtol=0., atol=1.e-8)
    print('box_models', digest, 'examples', len(y), 'held', info['held'], 'RMSE', errors)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base', type=Path)
    learn(cli.parse_args().base)
