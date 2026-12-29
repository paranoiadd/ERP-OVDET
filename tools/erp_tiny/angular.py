"""Estimate local category evidence against the same panorama at other longitudes."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

try:
    from .context import TRAIN, TEACHER, OLD_DIGEST
    from .geometry import canonical_short
except ImportError:
    from context import TRAIN, TEACHER, OLD_DIGEST
    from geometry import canonical_short


BINS = np.deg2rad([15., 45., 90.])
TURNS = 24
MODES = ('plane', 'wrap', 'sphere', 'shuffle', 'base')


def centers(boxes, w, h):
    pos = .5 * (boxes[:, :2] + boxes[:, 2:]) / [w, h]
    return (pos - .5) * [2*np.pi, np.pi]


def separation(points, context, mode):
    """Arrays broadcast across targets and predictors. Angles are in radians."""
    dx = np.abs(points[..., 0] - context[..., 0])
    a, b = points[..., 1], context[..., 1]
    if mode == 'plane':
        return np.hypot(dx, a-b)
    if mode == 'wrap':
        return np.hypot(np.minimum(dx, 2*np.pi-dx), a-b)
    if mode == 'sphere':
        angle = np.sin(a)*np.sin(b) + np.cos(a)*np.cos(b)*np.cos(dx)
        return np.arccos(np.clip(angle, -1., 1.))
    raise ValueError('unknown image geometry')


def neighborhoods(targets, positions, labels, mode):
    # Group the nearest instance of each context category. A crowd has one vote per class.
    order = np.argsort(labels, kind='stable')
    unique, start = np.unique(labels[order], return_index=True)
    if not len(start):
        return unique, np.empty(targets.shape[:-1]+(0,), dtype=int)
    distances = separation(targets[..., None, :], positions[order], mode)
    closest = np.minimum.reduceat(distances, start, axis=-1)
    return unique, np.searchsorted(BINS, closest, side='right')


def contrasts(centers_xy, labels, context_mask, geometry, shift):
    """Return a weighted histogram for the real and the longitude-permuted candidate."""
    n = len(centers_xy)
    rotated = np.broadcast_to(centers_xy, (TURNS, n, 2)).copy()
    rotated[:, :, 0] = ((rotated[:, :, 0] + np.arange(TURNS)[:, None] * (2*np.pi/TURNS)
                         + np.pi) % (2*np.pi) - np.pi)
    rotated[0] = centers_xy
    keys, bins = neighborhoods(rotated, centers_xy[context_mask], labels[context_mask], geometry)
    joint = np.eye(len(BINS)+1)[bins]
    # One target class contributes total mass one per image.
    _, inverse, count = np.unique(labels, return_inverse=True, return_counts=True)
    weights = (labels[:, None] != keys[None, :]) / count[inverse].reshape(-1, 1)
    return keys, joint[shift]*weights[:, :, None], joint.mean(0)*weights[:, :, None]


def samples(train, teacher, novel):
    if train['images'] != teacher['images'] or train['categories'] != teacher['categories']:
        raise ValueError('incompatible vocabulary or image split')
    grouped = defaultdict(list)
    for a in train['annotations']:
        if a['category_id'] in novel:
            raise ValueError('expected only human Base labels')
        if not a.get('iscrowd'):
            grouped[a['image_id']].append((a['category_id'], *a['bbox']))
    for a in teacher['annotations']:
        if a['category_id'] in novel and a['score'] >= (.18 if len(set(a['views'])) >= 2 else .35):
            grouped[a['image_id']].append((a['category_id'], *a['bbox']))
    for im in train['images']:
        w, h = im['width'], im['height']
        rows = grouped[im['id']]
        if w != 2*h or not rows:
            continue
        a = np.asarray(rows, dtype=float)
        if not np.isfinite(a).all() or np.any(a[:, 3:] <= 0):
            raise ValueError('invalid input box')
        boxes = a[:, 1:].copy()
        boxes[:, 2:] += boxes[:, :2]
        large = canonical_short(boxes, w, h) >= 24.
        if large.any():
            yield centers(boxes, w, h), a[:, 0].astype(int), large


def shrink(actual, null):
    """Smooth the same-scene reference before shrinking sparse positive histograms to it."""
    ref = (null+.5)/(null.sum(-1, keepdims=True)+.5*null.shape[-1])
    total = actual.sum(-1, keepdims=True)
    if not np.allclose(total, null.sum(-1, keepdims=True)):
        raise ValueError('unpaired observations')
    positive = (actual + .5 + 20.*ref)/(total+.5*actual.shape[-1]+20.)
    return np.where(total > 0., np.log(positive/ref), 0.)


@dataclass(frozen=True)
class Angular:
    geometry: str
    lift: np.ndarray
    usable: np.ndarray

    @classmethod
    def fit(cls, examples, n, mode, novel):
        if mode not in MODES:
            raise ValueError('unsupported context mode')
        rng = np.random.default_rng(3407)
        geometry = mode if mode in ('plane','wrap') else 'sphere'
        actual = np.zeros((n+1,n+1,len(BINS)+1))
        null = np.zeros_like(actual)
        for xy, labels, mask in examples:
            shift = rng.integers(TURNS) if mode == 'shuffle' else 0
            keys, true, ref = contrasts(xy, labels, mask, geometry, shift)
            idx = labels[:,None], keys[None,:]
            np.add.at(actual, idx, true)
            np.add.at(null, idx, ref)
        usable = np.ones(n+1, bool)
        usable[0] = False
        if mode == 'base':
            usable[list(novel)] = False
        return cls(geometry, shrink(actual, null), usable)

    def rerank(self, rows, native, w, h):
        if w != 2*h or not len(rows) or not len(native):
            return rows.copy()
        classes = native[:, 0].astype(int)
        targets = rows[:, 0].astype(int)
        if min(classes.min(),targets.min()) < 1 or max(classes.max(),targets.max()) >= len(self.usable):
            raise ValueError('expected one-based COCO labels')
        reliable = ((native[:, 1] >= .1) & self.usable[classes] &
                    (canonical_short(native[:, 2:], w, h) >= 24.))
        if not reliable.any():
            return rows.copy()
        xy = centers(rows[:, 2:], w, h)
        ref = centers(native[reliable, 2:], w, h)
        keys, bins = neighborhoods(xy, ref, classes[reliable], self.geometry)
        weights = np.zeros(len(self.usable))
        np.maximum.at(weights, classes[reliable], native[reliable, 1])
        weight = (targets[:, None] != keys[None, :]) * weights[keys]
        local = self.lift[targets[:, None], keys[None, :], bins]
        shift = (weight*local).sum(1)/np.maximum(1.,weight.sum(1))
        strength = np.clip((56.-canonical_short(rows[:, 2:],w,h))/32.,0.,1.)
        odds = np.exp(strength*np.clip(shift,-np.log(4.),np.log(4.)))
        keep = odds != 1.
        out = rows.copy()
        p = (rows[keep, 1] - .01) / .99
        q = odds[keep]
        out[keep, 1] = .01 + .99*p*q/(1.-p+p*q)
        return out[np.argsort(-out[:, 1],kind='stable')]


def estimates(modes=MODES):
    annotations, boxes = TRAIN.read_bytes(), TEACHER.read_bytes()
    train, teacher = json.loads(annotations), json.loads(boxes)
    rules = json.loads((TRAIN.parents[1]/'manifests/split_rules.json').read_bytes())
    novel = {i for cohort in rules['cohorts'].values() for i in cohort}
    if (sha256(annotations).hexdigest() != teacher['info']['train_sha256'] or
            sha256(boxes).hexdigest() != OLD_DIGEST or len(novel) != 18):
        raise ValueError('unexpected training data')
    data = list(samples(train, teacher, novel))
    return {k: Angular.fit(data,len(train['categories']),k,novel) for k in modes}
