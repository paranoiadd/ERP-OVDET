"""Choose one trained student for each observed view, without repeating any forward."""
from itertools import product

import numpy as np

try:
    from .student_prior import PROFILES, reconsider
except ImportError:
    from student_prior import PROFILES, reconsider


PROFILE = 'combo_nested_prior_budget_protected'
KEYS = tuple(''.join(t) for t in product('ab', repeat=3))
VIEWS = ('native', 'middle', 'fine')


def route(key, width, height):
    """On a large image omit the middle slot. Never redirect the fine view to it."""
    if key not in KEYS or width <= 0 or height <= 0:
        raise ValueError('three binary choices and a valid image size required')
    middle = PROFILES[PROFILE].has_middle(width, height)
    return key if middle else key[0] + key[2]


def select_views(key, a, b, width, height):
    active = route(key, width, height)
    if len(a) != len(active) or len(b) != len(active):
        raise ValueError('views from the two models must use the same layout')
    raw = [(a if source == 'a' else b)[j] for j, source in enumerate(active)]
    if any(x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all() for x in raw):
        raise ValueError('invalid per-view detections')
    return raw


def detect(key, a, b, width, height, model, quality, prior, *, zero_based):
    raw = select_views(key, a, b, width, height)
    # The same native observation also supplies the scene prior. No hidden extra view.
    return reconsider(PROFILE, prior, raw, width, height, model, quality, zero_based=zero_based)


def contrasts(scores):
    """Factorial marginal effects and Shapley decomposition of bbb minus aaa."""
    if set(scores) != set(KEYS) or not np.isfinite(list(scores.values())).all():
        raise ValueError('all eight assignments must be measured')
    out = {}
    for i, name in enumerate(VIEWS):
        steps = {}
        for key in KEYS:
            if key[i] == 'b':
                continue
            endpoint = key[:i] + 'b' + key[i+1:]
            steps[key] = scores[endpoint] - scores[key]
        # Equal weight for all 3! orders, i.e. 1/3, 1/6, 1/6, 1/3.
        out[name] = dict(
            marginal=sum(steps.values()) / 4.,
            contribution=sum(v * (1./6. if k.count('b') == 1 else 1./3.) for k, v in steps.items()),
            minimum=min(steps.values()), maximum=max(steps.values()),
        )
    if not np.isclose(sum(v['contribution'] for v in out.values()), scores['bbb'] - scores['aaa'],
                      rtol=1.e-7, atol=1.e-8):
        raise ValueError('nonadditive allocation')
    return out
