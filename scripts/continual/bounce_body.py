"""Public, delayed-encoder forward learning. Radians in, radians out.

There are no simulator, camera or actuator dependencies here. An exchange has
three distinct events: forecast a candidate, commit the actual issued reference,
then learn from a new measured encoder position. Only the latter two make a pair.
"""
from dataclasses import dataclass

import numpy as np

UNIT = 2*np.pi/4096
STRIDE = 5.2/60
WIDTH = 5


def vector(x):
    v = np.asarray(x, dtype=float)
    if v.shape != (WIDTH,) or not np.isfinite(v).all():
        raise ValueError("Expected five finite joint values")
    return v.copy()


@dataclass(frozen=True)
class Reading:
    q: np.ndarray
    motion: np.ndarray
    ref: np.ndarray
    recent: np.ndarray
    older: np.ndarray

    def features(self, issued):
        # Bounded channels keep full-speed table strokes from overwhelming
        # small encoder changes. The same basis is shared between joints.
        x = np.stack((self.ref-self.q, self.motion, self.recent, self.older, issued), axis=1)
        return np.column_stack((np.tanh(x/.020), np.tanh(x/.004), x/.080))


class Body:
    """Regularized per-joint regression with a transferable common prior."""
    def __init__(self, prior=None):
        self.gram = np.tile(np.eye(15)*.03, (WIDTH, 1, 1))
        self.rhs = np.zeros((WIDTH, 15))
        if prior is not None:
            self.rhs[:] = self.gram @ prior
        self.coef = self.solve()
        self.n = 0
        self.reset()

    def reset(self):
        """Forget pending action and temporal context, preserving fitted weights."""
        self.reading = self.pending = None

    def solve(self):
        return np.linalg.solve(self.gram, self.rhs[..., None])[..., 0]

    def observe(self, q, ref, recent, older, *, learn=True, broken=False):
        q, ref, recent, older = map(vector, (q, ref, recent, older))
        motion = np.zeros(WIDTH)
        error = None
        if self.pending is not None:
            old, issued, predicted = self.pending
            motion = q-old.q
            error = motion-predicted
            if learn:
                self.fit(old, np.roll(issued, 1) if broken else issued, motion)
        self.reading = Reading(q, motion, ref, recent, older)
        self.pending = None
        return error

    def fit(self, before, issued, motion):
        x = before.features(issued)
        self.gram += x[:, :, None]*x[:, None, :]
        self.rhs += x*motion[:, None]
        self.coef = self.solve()
        self.n += 1

    def predict(self, increment):
        if self.reading is None:
            raise ValueError("Supply fresh feedback first")
        return np.einsum("ij,ij->i", self.reading.features(vector(increment)), self.coef)

    def commit(self, actual):
        """Record an acknowledged increment, including an issued zero."""
        if self.pending is not None:
            raise RuntimeError("Missing feedback for the last issued action")
        actual = vector(actual)
        pred = self.predict(actual)
        self.pending = self.reading, actual, pred.copy()
        return pred

    def leverage(self, increment):
        """Dimensionless feature leverage, not a calibrated error probability."""
        x = self.reading.features(vector(increment))
        return np.sum(x*np.linalg.solve(self.gram, x[..., None])[..., 0], axis=1)


def table_prior(episodes):
    """Pool public transitions across axes once, without assuming joint identities."""
    gram = np.eye(15)*.03
    rhs = np.zeros(15)
    n = 0
    for episode in episodes:
        for before, issued, movement in episode:
            x = before.features(issued)
            gram += x.T@x
            rhs += x.T@movement
            n += 1
    if not n:
        raise ValueError("No measured transitions")
    return np.linalg.solve(gram, rhs), n
