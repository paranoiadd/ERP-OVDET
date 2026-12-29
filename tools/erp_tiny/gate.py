"""One card per queue. Ownership is proven from GPU process records, not utilization."""
import re
from dataclasses import dataclass

DELAY = 60.0
PREFERRED = (3, 0, 1, 2)
EXPERIMENT = re.compile(r'[a-z][a-z0-9_]{1,44}\Z')
UUIDS = (
    'GPU-8d6d6c97-3d52-73ff-3ca0-6f37048375e0',
    'GPU-e59a82c8-4494-bee3-2c3d-c36e5d893808',
    'GPU-620098c8-2d40-724e-d93b-673426b08dea',
    'GPU-f691ab29-87fe-3b0c-e275-040df1200964',
)


@dataclass
class Card:
    idle_since: float = None
    previous: str = 'unknown'
    last_scan: float = None
    own_token: str = None
    interrupted: bool = False
    exclusive_since: float = None


class Ownership:
    """Observe one continuous idle minute unless following our own verified process."""
    def __init__(self):
        self.cards = [Card() for _ in UUIDS]
        self.prefer = None

    def note_job(self, index, token, resumed=False):
        c = self.cards[index]
        if token != c.own_token:
            c.own_token = token
            # A reconnected monitor may have missed a co-tenant. Establish a
            # fresh minute of exclusive use before accepting an own-job handoff.
            c.interrupted = bool(resumed)
            c.exclusive_since = None
        self.prefer = index

    def observe(self, rows, now, active=None, finished=None):
        # The completion token is accepted only if we already saw this job run.
        eligible = []
        order = sorted(PREFERRED, key=lambda i: i != self.prefer)
        for i in order:
            c = self.cards[i]
            x = rows.get(i, {})
            state = x.get('state', 'unknown') if x.get('uuid') == UUIDS[i] else 'unknown'
            if active and active[0] == i:
                self.note_job(i, active[1])
            if c.own_token and c.last_scan is not None and now - c.last_scan > 12:
                c.interrupted = True
            if active and active[0] == i and state == 'own' and c.interrupted:
                if c.exclusive_since is None or c.last_scan is None or now - c.last_scan > 12:
                    c.exclusive_since = now
                if now - c.exclusive_since >= DELAY:
                    c.interrupted = False
            elif state != 'own' or not active or active[0] != i:
                c.exclusive_since = None
            if state != 'free':
                c.idle_since = None
                if state != 'own':
                    c.interrupted = True
                    c.own_token = None if not active or active[0] != i else active[1]
            elif active and active[0] == i:
                c.idle_since = None
            else:
                ended_ours = bool(finished and finished == (i, c.own_token) and not c.interrupted)
                if ended_ours:
                    c.idle_since = now - DELAY
                elif c.last_scan is None or now - c.last_scan > 12 or c.idle_since is None:
                    c.idle_since = now
                if now - c.idle_since >= DELAY:
                    eligible.append(i)
            c.previous, c.last_scan = state, now
        return [] if active else eligible

    def delayed(self, i, now):
        c = self.cards[i]
        return None if c.idle_since is None else round(max(0.0, DELAY - (now - c.idle_since)), 1)


def validate_job(j):
    if not isinstance(j, dict) or not EXPERIMENT.fullmatch(j.get('id', '')):
        raise ValueError('invalid job ID')
    allowed = {'id','action','profile','source','seed','steps','minutes','config','description','train_sha','save'}
    if set(j) - allowed or j['action'] not in ('infer','smoke','train'):
        raise ValueError('action')
    if (not all(EXPERIMENT.fullmatch(j.get(k,'')) for k in ['config','profile','source'])
            or not isinstance(j['seed'],int) or not 0<j['seed']<2**32
            or not 2<=j['minutes']<=4000 or not 0<=j['steps']<=90000):
        raise ValueError('job parameters')
    if j['action']=='train' and j['steps']<100:
        raise ValueError('empty training')
    return j


def evidence_limit(job, member=None):
    """The optional 3,402-view cache holds at most 3,100 x 6 float32 values per view."""
    probe = (job.get('action') == 'infer' and job.get('profile') == 'combo_nested_budget_band_joint'
             and job.get('save') == 'view_stages')
    # Arrays use at most 242 MiB including the index. Allow space for headers
    # and compression overhead only for this named record and the enclosing ZIP.
    if member is None:
        return (145 + (245 if probe else 0)) << 20
    return (245 if probe and member == 'view_stages.npz' else 95) << 20
