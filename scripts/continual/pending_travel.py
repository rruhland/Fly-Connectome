"""CL918. Predict delayed movement from accepted joint references in degrees."""
from pathlib import Path

import numpy as np

from . import feedback_state as old

ROOT = Path('artifacts/cl918_pending_travel')
GENERIC = np.tile(old.IMPULSE, (3, 1))


class Response:
    """Independent online ridge filters with a discrete delay per joint."""

    def __init__(self, prior, delays=5):
        self.weights = np.stack([np.pad(prior[:, :8-i], ((0, 0), (i, 0))) for i in range(delays)])
        keep = np.arange(8)[None, :] >= np.arange(delays)[:, None]
        self.cov = np.repeat((4.*np.eye(8)*keep[:, :, None])[:, None], 3, axis=1)
        self.logits = np.zeros((delays, 3))
        self.begin()

    def begin(self):
        self.commands = np.zeros((3, 8))
        self.previous = np.zeros(3)
        self.q = None

    def observe(self, q):
        if self.q is not None:
            x = self.commands
            err = q-self.q-(self.weights*x).sum(-1)
            self.logits -= .5*(err/.20)**2
            self.logits -= self.logits.max(0)
            v = np.einsum('daij,aj->dai', self.cov, x)
            gain = v/(1.+(v*x).sum(-1, keepdims=True))
            self.weights += gain*err[:, :, None]
            self.cov -= gain[:, :, :, None]*v[:, :, None, :]
        self.q = q.copy()

    def issue(self, u):
        self.commands[:, 1:] = self.commands[:, :-1].copy()
        self.commands[:, 0] = u-self.previous
        self.previous = u.copy()

    def posterior(self):
        w = np.exp(self.logits)
        return w/w.sum(0)

    def predict(self, tape):
        # Conditional forecast. Do not update from hypothetical movement.
        coefficients = (self.posterior()[:, :, None]*self.weights).sum(0)
        history, prev = self.commands.copy(), self.previous
        result = np.zeros(3)
        for u in tape:
            history[:, 1:] = history[:, :-1].copy()
            history[:, 0] = u-prev
            result += (coefficients*history).sum(1)
            prev = u
        return result


def models(prior):
    return dict(table=Response(prior), rotated=Response(np.roll(prior, -1, axis=0)),
                generic=Response(GENERIC), direct=Response(prior, 1), commands=Response(GENERIC, 1))


def condition(q, u, group):
    for model in group.values():
        model.begin()
    for t, x in enumerate(q):
        for model in group.values():
            model.observe(x)
        yield t
        for model in group.values():
            model.issue(u[t])


def effect(q, u, prior, start):
    # The evaluator supplies two candidate command tapes only after
    # conditioning on the identical observed prefix through start.
    np.testing.assert_array_equal(q[0, :start+1], q[1, :start+1])
    np.testing.assert_array_equal(u[0, :start], u[1, :start])
    m = models(prior)
    for i in condition(q[0], u[0], m):
        if i == start:
            break
    assert i == start
    y = (q[1, i+3]-q[0, i+3])
    predictions = {k: a.predict(u[1, i:i+3])-a.predict(u[0, i:i+3]) for k, a in m.items()}
    predictions['still'] = np.zeros(3)
    return dict(t=i, observed=y.tolist(), predictions={k: v.tolist() for k, v in predictions.items()})


def predict(q, u, group):
    rows = []
    for i in condition(q, u, group):
        if i+1 >= len(q):
            break
        hold = i+3 < len(q) and np.all(u[i:i+3] == (u[i-1] if i else 0.))
        for name, n in [('next', 1), ('pending', 3)]:
            if n == 3 and not hold:
                continue
            y = q[i+n]-q[i]
            tape = np.tile(u[i], (n, 1))
            forecasts = {k: a.predict(tape) for k, a in group.items()}
            forecasts['still'] = np.zeros(3)
            rows.append(dict(t=i, kind=name, observed=y.tolist(),
                             predictions={k: v.tolist() for k, v in forecasts.items()}))
    return rows
