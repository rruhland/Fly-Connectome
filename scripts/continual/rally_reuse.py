"""CL1777. Learn the lateral effort required by waiting for a later cue."""
from pathlib import Path

import numpy as np

from . import intercept_memory as motor

ROOT = Path('artifacts/cl1777_rally_reuse')
LOCK = '980b4b12c1d58c55c047d218a2b4d6eb9ce28e8e4e0ffeaef133f5f4631e8982'
SCALE = np.array([.15, .2, .2, .8, 1., 1.])
ROLES = ('update', 'fixed', 'reset', 'cold', 'rotate')


def waiting(bank, f):
    idx, w = motor.address(bank[0], f)
    code = w@bank[1][idx]
    duration = max(7., 60*f[2]+code[10])-4.5
    return ((code[:5]-4*code[5:10])/duration)[[0, 4]]


def practice(games, bank):
    samples = []
    for g in games:
        point, = g['points']
        obs = point['obs']
        for a, b in zip(g['requests'], g['requests'][1:]):
            cue = b['tick']
            credit = next(i for i in range(a['tick']+1, cue+1) if obs[i][0])
            first = next(obs[i][1] for i in range(credit, cue) if obs[i][1] is not None and obs[i][1][4]<-.85)
            samples.append((np.asarray(first)/SCALE, waiting(bank, np.array(b['choice']['f']))))
    return samples


def predict(pairs, key, rotated=False):
    """CL927 local affine readout, here with a two-component target."""
    if len(pairs) < 8:
        return np.zeros(2)
    x, y = map(np.asarray, zip(*pairs))
    if rotated:
        y = np.roll(y, len(y)//2, axis=0)
    d = x-key
    cost = (d*d).sum(axis=1)
    i = np.argsort(cost, kind='stable')[:32]
    w = np.exp(-.5*(cost[i]-cost[i[0]])/max(.2, .5*cost[i[7]]))
    basis = np.column_stack((np.ones(len(i)), d[i]))
    gram = basis.T@(w[:, None]*basis)+np.diag([0.]+[.08]*6)
    return np.linalg.solve(gram, basis.T@(w[:, None]*y[i]))[0]


class Timing:
    def __init__(self, prior, role):
        if role not in ROLES or not prior:
            raise ValueError(role)
        self.role = role
        self.prior = list(prior)
        self.limit = float(np.quantile([np.linalg.norm(y) for _, y in prior], .75))
        self.pairs = [] if self.role == 'cold' else self.prior.copy()

    def start(self):
        if self.role == 'reset':
            self.pairs = self.prior.copy()

    def choose(self, packet):
        return predict(self.pairs, np.asarray(packet)/SCALE, self.role == 'rotate')

    def early(self, estimate):
        return bool(np.linalg.norm(estimate) > self.limit)

    def observe(self, packet, label):
        if self.role != 'fixed':
            self.pairs.append((np.asarray(packet)/SCALE, label.copy()))
