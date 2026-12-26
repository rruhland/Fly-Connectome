"""CL1562. Separate updating the movement lookup from retiming its examples."""
from pathlib import Path

import numpy as np

from . import motion_attention as motor

ROOT = Path('artifacts/cl1562_optical_channels')
SCALE = np.array([.03, .03, .01])
K = 4


def ratio(cross, norm):
    return np.clip(cross / norm, 0., 1.5)


class History:
    """The public rolling and split fits plus a ledger for deletion audits."""
    def __init__(self):
        self.cross = np.zeros(3)
        self.norm = np.ones(3)
        self.writes = []

    def observe(self, evidence, error):
        x = np.asarray(evidence)[:3] / SCALE
        y = np.asarray(error)[:3] / SCALE
        cross = np.array([x @ y, x[:2] @ y[:2], x[2] * y[2]])
        norm = np.array([x @ x, x[:2] @ x[:2], x[2] ** 2])
        self.cross += cross
        self.norm += norm
        self.writes.append([cross[0], norm[0]])

    def full(self):
        return float(ratio(self.cross[0], self.norm[0]))

    def influential(self):
        if not self.writes:
            return None, self.full()
        x, n = np.array(self.writes).T
        omitted = ratio(self.cross[0] - x, np.maximum(self.norm[0] - n, 1.))
        j = int(np.argmax(abs(omitted - self.full())))
        return j, float(omitted[j])

    def gains(self, frozen=None):
        j, omit = self.influential()
        full = self.full()
        pairs = dict(rolling=[full, full], raw=[0., 0.], unit=[1., 1.],
                     phase=[0., full], lookup=[full, 0.], omit=[omit, omit],
                     restore_phase=[omit, full], restore_lookup=[full, omit],
                     split=ratio(self.cross[1:], self.norm[1:]).tolist())
        if frozen is not None:
            pairs['frozen'] = [frozen, frozen]
        return j, pairs


def retrieve(train, query, duration):
    """CL404 signed interpolation, with a separate target duration for alignment."""
    keys, values = train
    dx = (keys - query) / motor.SCALE
    cost = np.sum(dx * dx, axis=1)
    idx = np.argsort(cost, kind='stable')[:32]
    d = dx[idx]
    w = np.exp(-.5 * (cost[idx] - cost[idx[0]]) / max(.2, cost[idx[7]] * .5))
    basis = np.column_stack([np.ones(len(idx)), d])
    gram = basis.T @ (w[:, None] * basis) + np.diag([0.] + [.08] * d.shape[1])
    w *= basis @ np.linalg.solve(gram, np.eye(len(gram))[0])
    w /= w.sum()
    rates = motor.align(values[idx], keys[idx, 2], duration)
    return np.clip(np.einsum('i,ijk->jk', w, rates), -.8, .8)


def revise(train, key, original, delta, weight, lookup, phase):
    q = key.copy()
    q[:6] += (weight * lookup) * delta
    duration = key[2] + (weight * phase) * delta[2]
    if duration <= 0. or q[2] <= 0.:
        return original.copy()
    u = retrieve(train, q, duration)
    u[K:2*K] += (u[:K] - original[:K]).mean(0)
    u[:K] = original[:K]
    return np.clip(u, -.8, .8)


def error(first, later, delta, weight, gains):
    """Grade against a *recorded* later crossing, never used for current readout."""
    if later is None:
        return None
    lookup, phase = gains
    expected = first[:3] + weight * np.array([lookup, lookup, phase]) * delta[:3]
    return float(np.linalg.norm((expected - later[:3]) / SCALE))
