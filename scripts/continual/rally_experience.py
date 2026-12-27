"""CL1888. Infer camera translation after each award on the chosen action."""
from pathlib import Path

import numpy as np

from . import intercept_memory as motor, pulse_feedback as rounding

ROOT = Path('artifacts/cl1888_rally_experience')
PLAN = ROOT/'PROTOCOL.md'
LOCK = '40424a7bbc2c9217557260a7af26e39e585f301b18bc0c6be5609ed5b7d37228'
TRIALS = ROOT/'trials.json.gz'
REPORT = ROOT/'results.json'
SHIFT = Path('artifacts/cl159_signed_gap/observations.npz')
STATES = np.array([0., -.05, .05])
PRIOR = np.array([.6, .2, .2])
ROLES = ('carry', 'frozen', 'reset', 'latest', 'reverse', 'wins', 'faults', 'geometry')


def translate(cue, x):
    moved = np.array(cue, dtype=float)
    moved[0] += x
    return moved


def issue(bank, observed, ref, limits, action):
    """Decode the five rate sequences at one corrected forecast."""
    query = translate(observed, -STATES[action])
    idx, weights = motor.address(bank[0], query)
    code = weights @ bank[1][idx]
    commands = motor.decode(code, query[2]*60., ref, limits)
    return rounding.quantize(ref, limits, commands), code


def radii(arm, shift, ref, observed, code, offsets=STATES):
    """CL921 endpoint estimate at possible alignments of this movement."""
    dt = code[10]/60.
    v = observed[3:]
    acceleration = np.array([0., 0., -9.81]) - .13*np.linalg.norm(v)*v
    arrival = np.array([observed[0], -1.53, observed[1]]) + dt*(v+.5*dt*acceleration)
    pose = arm.pose(ref+code[:5])[0]
    gaps = arrival-pose[:3]-shift - np.outer(offsets, [1., 0., 0.])
    normal = pose[3:]
    return np.linalg.norm(gaps-np.outer(gaps @ normal, normal), axis=1)


class Curve:
    def __init__(self, samples):
        self.distances, self.legal = np.array(samples, dtype=float).T

    def __call__(self, gaps):
        w = np.exp(-.5*((gaps[:, None]-self.distances)/.015)**2)
        return np.clip((.5+w @ self.legal)/(1.+w.sum(1)), .02, .98)


class Belief:
    """Only the posterior persists. The likelihood model stays fixed."""
    def __init__(self, curve, role='carry'):
        if role not in ROLES:
            raise ValueError(role)
        self.curve, self.role = curve, role
        self.p = PRIOR.copy()

    def start(self):
        if self.role == 'reset':
            self.p = PRIOR.copy()

    def choose(self):
        return int(np.argmax(self.p))

    def observe(self, gaps, legal):
        if self.role == 'frozen' or self.role == ('faults' if legal else 'wins'):
            return
        if self.role == 'geometry':
            likelihood = .02 + .96/(1.+np.exp((gaps-.065)/.012))
        else:
            likelihood = self.curve(gaps)
        if self.role == 'reverse':
            likelihood = likelihood[[0, 2, 1]]
        prior = PRIOR if self.role == 'latest' else self.p
        post = prior*(likelihood if legal else 1.-likelihood)
        self.p = .95*post/post.sum() + .05*PRIOR


def practice(rows):
    return Curve([(g[0], y) for r in rows if r['panel'] == 909
                  for g, y in zip(r['distances'], r['wins'][0], strict=True)])


def history(rows, curve, role, stream):
    """Only expose the chosen column after committing to an action."""
    learner = Belief(curve, role) if role != 'supplied' else None
    for r in rows:
        if learner is None:
            k = 0 if stream == 'clean' else int(np.argmin(abs(STATES-r['bias'])))
            pre = None
        else:
            if r['leg'] == 1:
                learner.start()
            pre, k = learner.p.tolist(), learner.choose()
        index = k+(3 if stream == 'clean' else 0)
        legal = r['wins'][0][index]
        if learner is not None:
            learner.observe(np.array(r['distances'][index]), legal)
        yield dict(pre=pre, k=k, index=index, legal=legal)
