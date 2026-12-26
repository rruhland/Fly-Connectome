"""CL1577. Predict continuation of a public joint request, one read at a time."""
import numpy as np

from .relative_inverse import bounded


def features(target, changes, opening):
    """One example per pitch axis, relative to the beginning of this movement."""
    return np.column_stack((changes.T * [1., .7, .5],
                            np.full(3, changes[0].mean()),
                            np.full(3, .7 * changes[1].mean()),
                            target / 8., np.full(3, 4. if opening else 0.)))


class Memory:
    """Shared association between short movement prefixes and the next change."""

    def __init__(self):
        self.x = np.empty((256, 7))
        self.y = np.empty(256)
        self.used = 0

    def learn(self, x, y):
        if self.used + 6 > len(self.x):
            self.x = np.concatenate((self.x, np.empty_like(self.x)))
            self.y = np.concatenate((self.y, np.empty_like(self.y)))
        a = self.used
        self.x[a:a+3], self.y[a:a+3] = x, y
        self.x[a+3:a+6], self.y[a+3:a+6] = -x, -y
        self.x[a+3:a+6, -1] = x[:, -1]
        self.used += 6

    def reverse(self):
        """Control only. Invert labels already stored, leaving future labels alone."""
        self.y[:self.used] *= -1

    def forecast(self, x):
        fallback = .5 * x[:, 0]
        if not self.used:
            return np.clip(fallback, -8., 8.)
        out = np.empty(3)
        keys = self.x[:self.used]
        for axis, query in enumerate(x):
            diff = keys - query
            d = np.einsum('ij,ij->i', diff, diff)
            last = min(self.used, 8) - 1
            ids = np.flatnonzero(d <= np.partition(d, last)[last])
            w = 1 / (1 + d[ids])
            out[axis] = (w @ self.y[ids] + .25 * fallback[axis]) / (w.sum() + .25)
        return np.clip(out, -8., 8.)


class Movement:
    """Start a new activation without clearing long-term associations."""

    def __init__(self, memory, origin, learn=True, rate=None):
        self.memory = memory
        self.learn = learn
        self.rate = rate
        self.origin = np.asarray(origin, float)
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError("Expected three finite pitch angles in counts")
        self.target = np.zeros(3)
        self.changes = np.zeros((3, 3))
        self.position = np.zeros(3)
        self.step = np.zeros(3)
        self.key = None

    def receive(self, target):
        """A reference can teach the previous prediction only after it arrives."""
        target = np.asarray(target, float) - self.origin
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Invalid pitch request")
        delta = target - self.target
        if self.learn and self.key is not None:
            self.memory.learn(self.key, delta)
        self.changes[1:] = self.changes[:-1].copy()
        self.changes[0] = delta
        self.target = target
        self.key = features(target, self.changes, self.key is None)
        if self.rate is not None:
            return np.clip(self.rate * delta, -8., 8.)
        return self.memory.forecast(self.key)

    def write(self, target, limit):
        prediction = self.receive(target)
        self.step = bounded(self.target + prediction - self.position,
                            self.position, self.step, self.origin, limit)
        self.position += self.step
        return self.origin + self.position, prediction
