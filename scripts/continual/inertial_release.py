"""CL1665. Read out return rates from a public, recursively learned motor response."""
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/cl1665_inertial_release')
LOCK = '10b96235da1db53c22dbfa8ddde7e3a0b482ebe11973d04918673c09295c7cc5'
MODES = ('updating', 'rigid')


class Response:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.update = mode == 'updating'
        self.gram = np.tile(.25*np.eye(2), (5, 1, 1))
        self.cross = self.gram[:, :, 0].copy()

    def observe(self, error, velocity, displacement):
        if self.update:
            x = np.stack([error, velocity], axis=1)
            self.gram += x[:, :, None]*x[:, None, :]
            self.cross += x*displacement[:, None]

    def read(self):
        a = np.linalg.solve(self.gram, self.cross[..., None])[..., 0]
        return np.clip(a, [.03, -.1], [1.5, .9])


def project(delta, error, velocity, command, model):
    """Affine responses to rate basis vectors and initial motion. Constrain sum exactly."""
    n = max(12, int(np.ceil(1.4*np.max(abs(delta))/.8)))
    basis = np.pad(np.eye(n), ((0, 6), (0, 1)))
    # Last column is the free response. One column per prospective write precedes it.
    unit = np.eye(n+1)[-1]
    speed = [v[:, None]*unit for v in velocity]
    gap = error[:, None]*unit
    a, b = model.T[:, :, None]
    for u in basis:
        gap = gap+u
        speed.append(a*gap + b*speed[-1])
        gap -= speed[-1]
    d2v = np.diff(speed, n=2, axis=0)
    before = command[:, :, None]*unit
    future = np.broadcast_to(basis[:, None, :], (len(basis), 5, n+1))
    d2u = np.diff(np.concatenate([before, future]), n=2, axis=0)
    cost = np.vstack([d2v, np.sqrt(.1)*d2u, np.sqrt(.005)*future])
    gram = np.einsum('tij,tik->ijk', cost, cost)
    rhs = np.stack([-gram[:, :n, n], np.ones((5, n))], axis=-1)
    free, shift = np.linalg.solve(gram[:, :n, :n], rhs).T
    raw = free + shift*((delta-free.sum(0))/shift.sum(0))
    mean = delta/n
    offset = raw-mean
    room = .8-np.sign(offset)*mean
    ratio = room/np.maximum(abs(offset), 1.e-12)
    mix = np.minimum(ratio.min(0), 1.)
    return mean+mix*offset, mix


def release(q, ref, target, velocity, command, model, limits):
    stride, lo, hi = limits[:, :5]
    raw, mix = project((target-ref)/stride, (ref-q)/stride, velocity, command, model)
    path = ref+np.cumsum(raw, axis=0)*stride
    bounded = np.clip(path, lo, hi)
    excursion = abs(path-bounded).max(0)
    u = np.diff(np.vstack([ref, bounded]), axis=0)/stride
    assert np.max(abs(u)) < .8+1.e-10
    return np.clip(u, -.8, .8), mix, excursion


class Player:
    """Wrap the ordinary public learner. A fresh cue preempts recovery."""
    def __init__(self, agent, response):
        self.agent = agent
        self.response = response
        self.requests = agent.requests
        self.limits = agent.player.bank.limits[:, :5].copy()
        self.log = []

    def point(self):
        self.agent.point()
        self.previous = None
        self.v = np.zeros((2, 5))
        self.u = np.zeros((2, 5))

    def step(self, receipt, x, q, ref):
        agent = self.agent
        cmd = agent.step(receipt, x, q, ref)
        stride = self.limits[0]
        if self.previous is not None:
            dv = (q[:5]-self.previous)/stride
            self.response.observe((ref[:5]-self.previous)/stride, self.v[-1], dv)
            self.v[0], self.v[1] = self.v[1], dv
        self.previous = q[:5].copy()
        if agent.recovering:
            j = agent.phase-1-self.requests[-1]['recovery']
            if j == 0:
                model = self.response.read()
                self.plan, mix, clipped = release(
                    q[:5], ref[:5], agent.initial, self.v, self.u, model, self.limits)
                self.log.append(dict(tick=agent.phase-1, model=model.tolist(), n=len(self.plan),
                                     mix=mix.tolist(), excursion=clipped.tolist()))
            cmd = self.plan[j] if j < len(self.plan) else np.zeros(5)
        self.u[0], self.u[1] = self.u[1], cmd
        return cmd
