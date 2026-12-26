"""CL1539. Predict a short command block before its first intervention."""
from dataclasses import dataclass

import numpy as np

from . import signed_response as prior

SPEED = np.array([-1., -.5, 0., .5, 1.])
ERROR = np.array([-2., -1., -.5, -.25, 0., .25, .5, 1., 2.])
SIZE = len(SPEED)*len(ERROR)


def neighbor(knots, value):
    """Adjacent knot and interpolation fraction. No linear extrapolation."""
    value = np.clip(value, knots[0], knots[-1])
    lower = np.searchsorted(knots, value, side='right').clip(1, len(knots)-1)-1
    return lower, (value-knots[lower])/(knots[lower+1]-knots[lower])


def basis(speed, gap):
    i, a = neighbor(SPEED, speed)
    j, b = neighbor(ERROR, gap-speed)
    first = i*len(ERROR)+j
    indices = first[..., None]+[0, 1, len(ERROR), len(ERROR)+1]
    weights = np.stack(((1-a)*(1-b), (1-a)*b, a*(1-b), a*b), axis=-1)
    return indices, weights


@dataclass
class Response:
    table: np.ndarray
    low: np.ndarray
    high: np.ndarray
    stride: np.ndarray

    def copy(self):
        return Response(self.table.copy(), self.low, self.high, self.stride)

    def step(self, speed, gap):
        index, weight = basis(speed, gap)
        values = self.table[np.arange(5)[:, None], index]
        prediction = speed+(weight*values).sum(-1)
        return np.clip(prediction, self.low, self.high)

    def update(self, previous, current, measured, applied, *, exchange=False):
        """The newest measurement is the consequence of the already applied reference."""
        speed = (current-previous)/self.stride
        gap = (applied-current)/self.stride
        error = (measured-current)/self.stride-self.step(speed, gap)
        index, weight = basis(speed, gap)
        delta = .25*error[:, None]*weight/(.01+(weight**2).sum(-1, keepdims=True))
        axes = (np.arange(5)+int(exchange)) % 5
        self.table[axes[:, None], index] += delta

    def predict(self, prefix, applied):
        """Independent branches starting at the same read. No writes in the rollout."""
        q = np.broadcast_to(prefix[-1], (len(applied), 5))
        v = np.broadcast_to((prefix[-1]-prefix[-2])/self.stride, q.shape)
        trajectory = [q]
        for after in applied.transpose(1, 0, 2):
            v = self.step(v, (after-q)/self.stride)
            q = q+self.stride*v
            trajectory.append(q)
        return np.stack(trajectory, axis=1)


def acquire(cases, limits):
    stride = limits[0]
    inputs, outcomes, increments = [], [], []
    for case in cases:
        stop = min(min(case.steps), int(np.ceil(case.arrival)))-1
        refs = prior.references(case.ref, case.rate[:, :stop], limits)
        k = np.arange(prior.ORIGIN, stop)
        before = case.q[:, k]
        v = (before-case.q[:, k-1])/stride
        gap = (refs[:, k+1]-before)/stride
        inputs.append(np.stack((v, gap), axis=0).reshape(2, -1, 5))
        outcomes.append(((case.q[:, k+1]-before)/stride).reshape(-1, 5))
        # Separately refit the CL1526 diagonal difference control.
        du, dy = np.diff(refs, axis=1), np.diff(case.q[:, :stop+1], axis=1)
        x = prior.design(du[1:]-du[:1], dy[1:]-dy[:1])[:, k]
        increments.append((x.reshape(-1, 2, 5, prior.LAGS),
                           (dy[1:, k]-dy[:1, k]).reshape(-1, 5)))
    v, gap = np.concatenate(inputs, axis=1)
    observed = np.concatenate(outcomes)
    index, weight = basis(v, gap)
    table = np.empty((5, SIZE))
    for i in range(5):
        x = np.zeros((len(v), SIZE))
        x[np.arange(len(v))[:, None], index[:, i]] = weight[:, i]
        table[i] = np.linalg.solve(x.T@x+.1*np.eye(SIZE), x.T@(observed[:, i]-v[:, i]))
    response = Response(table, observed.min(0), observed.max(0), stride)
    x, y = [np.concatenate(parts) for parts in zip(*increments, strict=True)]
    diagonal = prior.fit(x, y, coupled=False, feedback=False)
    return response, diagonal, len(v)


class Player:
    """One persistent learner and paired ablations. Only the unchanged arm writes."""

    def __init__(self, response, diagonal):
        self.frozen = response
        self.online = response.copy()
        self.exchanged = response.copy()
        self.diagonal = diagonal

    def start(self):
        self.reset = self.frozen.copy()
        self.read = 1

    def observe(self, prefix, levels):
        if len(prefix) != len(levels) or len(prefix)-1 < self.read:
            raise ValueError('Read each common interval in order')
        for t in range(self.read+1, len(prefix)):
            for fitted in (self.online, self.reset, self.exchanged):
                fitted.update(*prefix[t-2:t+1], levels[t], exchange=fitted is self.exchanged)
        self.read = len(prefix)-1

    def predict(self, prefix, levels, applied):
        if len(prefix) != self.read+1 or len(levels) != len(prefix):
            raise ValueError('Need exactly the common prefix')
        outputs = {role: getattr(self, role).predict(prefix, applied)
                   for role in ('online', 'frozen', 'reset', 'exchanged')}
        length = min(prior.LAGS, len(levels))
        history = np.broadcast_to(levels[-length:], (len(applied), length, 5))
        du = np.diff(np.concatenate((history, applied), axis=1), axis=1)
        v = prior.rollout(du, self.diagonal)[:, -applied.shape[1]:]
        q = prefix[-1]+np.cumsum(v, axis=1)
        outputs['diagonal'] = np.concatenate((outputs['frozen'][:, :1], q), axis=1)
        outputs['zero'] = np.broadcast_to(outputs['frozen'][:1], outputs['frozen'].shape)
        return outputs


def choose(contrasts):
    """Select among the presented commands. No label or competition outcome."""
    plus, minus = contrasts[:2]
    delta = np.stack((np.zeros_like(plus), plus, minus))
    speed = delta[..., 0].mean(1)
    eligible = ((speed >= .05) & (abs(delta[..., 1]) <= .5).all(1)
                & (abs(delta[..., 2]) <= 3.).all(1))
    guarded = np.where(eligible, speed, 0.).argmax()
    return int(guarded), int(speed.argmax()), eligible
