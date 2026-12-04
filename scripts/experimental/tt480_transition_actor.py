"""No-backprop encoder-transition actor and instantaneous learned motor inverse.

Execution contains two fixed-feature readouts and actuator clipping. It never
uses a simulator, nominal rollout, expert, stroke tape, release ID or reward.
"""
from collections import deque
from pathlib import Path
from time import process_time

import numpy as np
from scipy.linalg import solve

DT = 1/60
HORIZON = 6
GOAL_SCALE = np.r_[np.full(5, .15), np.full(5, 4.)]
ROOT = Path('artifacts/tt480_transition_actor')


class History:
    def __init__(self, home):
        self.home = np.asarray(home)[:5]
        self.reset()

    def reset(self):
        self.q = None
        self.ref = None
        self.last_x = np.zeros(6)
        self.age = 100
        self.past = deque(maxlen=4)

    def observe(self, x, q, ref, stride):
        q, ref = np.asarray(q)[:5], np.asarray(ref)[:5]
        v = np.zeros(5) if self.q is None else (q-self.q)/DT
        previous = np.zeros(5) if self.ref is None else (ref-self.ref)/np.asarray(stride)[:5]
        seen = x is not None and np.isfinite(x).all()
        if seen:
            self.last_x = np.asarray(x).copy()
            self.age = 0
        else:
            self.age += 1
        center = np.array([0., -.3, 1., 0., 0., 0.])
        scale = np.array([.35, .9, .22, 1.5, 4., 3.])
        sight = (np.asarray(x)-center)/scale if seen else np.zeros(6)
        recent = (self.last_x-center)/scale if self.age < 12 else np.zeros(6)
        delayed = self.past[0] if len(self.past) == 4 else np.zeros(6)
        raw = np.r_[sight, (q-self.home), v/4., (ref-q)/.16,
                    previous/.8, recent, min(self.age, 12)/12., delayed, not seen]
        self.past.append(sight.copy())
        self.q, self.ref = q.copy(), ref.copy()
        context = np.r_[q-self.home, v/4., (ref-q)/.16, previous/.8]
        return np.clip(raw, -8., 8.), np.clip(context, -8., 8.), v


class Readout:
    def __init__(self, model):
        self.model = model

    @classmethod
    def fit(cls, x, y, width, seed, weights=None, basis=None):
        x, y = np.asarray(x), np.asarray(y)
        if basis is None:
            rng = np.random.default_rng(seed)
            basis = dict(center=x.mean(0), scale=np.maximum(x.std(0), .15),
                         projection=rng.normal(size=(x.shape[1], width))*1.5/np.sqrt(x.shape[1]),
                         offset=rng.uniform(-1., 1., width))
        model = {k: np.asarray(basis[k]).copy() for k in ('center', 'scale', 'projection', 'offset')}
        out = cls(model)
        A = out.features(x)
        w = np.ones(len(x)) if weights is None else np.asarray(weights)
        gram = A.T@(w[:, None]*A)
        penalty = np.full(A.shape[1], .20)
        penalty[0] = 1.e-8
        gram.flat[::len(gram)+1] += penalty
        model['coef'] = solve(gram, A.T@(w[:, None]*y), assume_a='pos')
        return cls(model)

    def features(self, x):
        m = self.model
        z = np.clip((np.atleast_2d(x)-m['center'])/m['scale'], -6., 6.)
        return np.c_[np.ones(len(z)), z, np.tanh(z@m['projection']+m['offset'])]

    def predict(self, x):
        return self.features(x)@self.model['coef']


def pack(demonstration, home, stride, owners=None):
    """Causal features and observed six-clock attainment, never teacher forecasts."""
    if len(demonstration) < HORIZON+2:
        return None
    memory = History(home)
    A, C, V = [], [], []
    for t, s in enumerate(demonstration):
        if s['t'] != t:
            raise ValueError('Actual clock missing from coaching stream')
        a, c, v = memory.observe(s['x'], s['q'], s['ref'], stride)
        A.append(a); C.append(c); V.append(v)
    A, C, V = map(np.asarray, (A, C, V))
    Q = np.array([s['q'][:5] for s in demonstration])
    U = np.array([s['u'][:5] for s in demonstration])
    count = len(Q)-HORIZON
    goal = np.c_[Q[HORIZON:]-Q[:-HORIZON], V[HORIZON:]]/GOAL_SCALE
    action_rows = np.ones(count, dtype=bool)
    if owners is not None:
        owner = np.asarray(owners, dtype=bool)
        action_rows = np.array([owner[t:t+HORIZON].all() for t in range(count)])
    return dict(actor=A[:count], inverse_context=C[:count],
                inverse=np.c_[C[:count], goal], goal=goal, action=U[:count],
                actor_rows=action_rows,
                # Give actual moving control support without erasing quiet/body recovery rows.
                weight=.35+np.minimum(1., np.mean(abs(U[:count]), axis=1)/.20))


def fit(samples, previous=None):
    inv = np.concatenate([s['inverse'] for s in samples])
    u = np.concatenate([s['action'] for s in samples])
    w = np.concatenate([s['weight'] for s in samples])
    actor = np.concatenate([s['actor'][s['actor_rows']] for s in samples])
    goal = np.concatenate([s['goal'][s['actor_rows']] for s in samples])
    wa = np.concatenate([s['weight'][s['actor_rows']] for s in samples])
    old = {} if previous is None else previous
    inverse = Readout.fit(inv, u, 384, 48061, w, old.get('inverse'))
    body = Readout.fit(actor, goal, 768, 48062, wa, old.get('actor'))
    return dict(actor=body.model, inverse=inverse.model,
                training_inverse_rows=len(inv), training_actor_rows=len(actor))


def save(path, package, home):
    arrays = {f'{a}_{k}': v for a in ('actor', 'inverse') for k, v in package[a].items()}
    arrays.update(home=np.asarray(home), horizon=HORIZON,
                  training_inverse_rows=package['training_inverse_rows'],
                  training_actor_rows=package['training_actor_rows'])
    np.savez_compressed(path, **arrays)


def load(path):
    with np.load(path) as z:
        package = {a: {k: z[f'{a}_{k}'].copy() for k in ('center', 'scale', 'projection', 'offset', 'coef')}
                   for a in ('actor', 'inverse')}
        package.update(home=z['home'].copy(), training_inverse_rows=int(z['training_inverse_rows']),
                       training_actor_rows=int(z['training_actor_rows']))
    return package


class Player:
    def __init__(self, path):
        package = load(path)
        self.body = Readout(package['actor'])
        self.inverse = Readout(package['inverse'])
        self.history = History(package['home'])
        self.reset()

    def reset(self):
        self.history.reset()
        self.armed = False
        self.calls = 0
        self.cpu = 0.

    def command(self, x, q, ref, stride, lo, hi):
        clock = process_time()
        f, c, _ = self.history.observe(x, q, ref, stride)
        if x is not None and x[4] < -.9:
            self.armed = True
        goal = self.body.predict(f)[0]
        u = self.inverse.predict(np.r_[c, goal])[0]
        u = np.r_[u, 0.]
        if not self.armed:
            # Preserve the unstruck initial feed, using public phase only.
            u = np.r_[(self.history.home-ref[:5])/stride[:5], 0.]
        u = np.clip(u, np.maximum(-.8, (lo-ref)/stride), np.minimum(.8, (hi-ref)/stride))
        self.calls += 1
        self.cpu += process_time()-clock
        return u
