"""Score small-object evidence against other categories detected in the global view.

The table is estimated from the training split only. All category indices passed to
this file are one-based COCO identifiers, including during live inference.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'data/four_datasets_merge/releases/v2/annotations/train_base.json'
TEACHER = ROOT / 'data/metadata/erp_v2_world_train.json'
OLD_DIGEST = '714c4448d3fc994f06e4abf15ef249722fe5e5ad728d6d61b70eb4c277ab9ce5'


def presence(train, teacher, novel):
    """Each class gets at most one vote per image, regardless of crowd density."""
    if train['images'] != teacher['images'] or train['categories'] != teacher['categories']:
        raise ValueError('incompatible vocabulary or image list')
    classes = [a['id'] for a in train['categories']]
    if classes != list(range(1, len(classes)+1)) or not set(novel) <= set(classes):
        raise ValueError('expected contiguous one-based category IDs')
    images = {im['id']: i for i, im in enumerate(train['images'])}
    table = np.zeros((len(images), len(classes)+1), np.float64)
    for gt in train['annotations']:
        if gt['category_id'] in novel:
            raise ValueError('expected only Base annotations')
        if not gt.get('iscrowd'):
            table[images[gt['image_id']], gt['category_id']] = 1
    for pred in teacher['annotations']:
        label = pred['category_id']
        if label not in novel:
            continue
        score = .18 if len(set(pred['views'])) >= 2 else .35
        if pred['score'] >= score:
            table[images[pred['image_id']], label] = 1
    return table


@dataclass(frozen=True)
class Context:
    log_lift: np.ndarray
    usable: np.ndarray

    @classmethod
    def from_training(cls, mode='all'):
        raw = TRAIN.read_bytes()
        boxes = TEACHER.read_bytes()
        teacher = json.loads(boxes)
        if sha256(boxes).hexdigest() != OLD_DIGEST or sha256(raw).hexdigest() != teacher['info']['train_sha256']:
            raise ValueError('training table identity')
        rules = json.loads((TRAIN.parents[1]/'manifests/split_rules.json').read_bytes())
        novel = {i for cohort in rules['cohorts'].values() for i in cohort}
        table = presence(json.loads(raw), teacher, novel)
        if table.shape != (2865, 72) or len(novel) != 18:
            raise ValueError('expected training panoramas and v2 vocabulary')
        return cls.estimate(table, mode, novel)

    @classmethod
    def estimate(cls, table, mode, novel):
        if mode not in ('base', 'all', 'shuffle'):
            raise ValueError('invalid context policy')
        # For a negative control, destroy co-occurrence while keeping all marginal counts.
        predictors = np.random.default_rng(3407).permutation(table) if mode == 'shuffle' else table
        frequency = table.sum(0)
        prior = frequency / len(table)
        usable = frequency > 0
        if mode == 'base':
            usable[list(novel)] = False
        # Shrink pair probabilities toward independence on rare classes.
        conditional = (table.T @ predictors + 10*prior) / (frequency[:, None] + 10)
        lift = np.ones_like(conditional)
        np.divide(conditional, prior, out=lift, where=prior > 0)
        return cls(np.log(lift), usable)

    def weights(self, coarse):
        n = len(self.usable)
        evidence = np.zeros(n, dtype=np.float64)
        if len(coarse):
            labels = coarse[:, 0].astype(int)
            if labels.min() < 1 or labels.max() >= n:
                raise ValueError('context features require one-based labels')
            np.maximum.at(evidence, labels, coarse[:, 1])
        evidence[(evidence < .10) | ~self.usable] = 0.
        # Never let the proposed class support or disqualify itself.
        others = np.broadcast_to(evidence, (n, n)).copy()
        np.fill_diagonal(others, 0.)
        mean = (others * self.log_lift).sum(1) / np.maximum(1., others.sum(1))
        return np.exp(np.clip(mean, -np.log(8.), 0.))

    def apply(self, coarse, detail):
        adjusted = detail.copy()
        if len(detail):
            labels = detail[:, 0].astype(int)
            if labels.min() < 1 or labels.max() >= len(self.usable):
                raise ValueError('detail boxes require one-based labels')
            adjusted[:, 1] *= self.weights(coarse)[labels]
        return adjusted
