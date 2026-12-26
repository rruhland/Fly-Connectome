"""CL1550. Convert a nominal pitch write to an increment on the observed arm."""

import numpy as np

TAPS = 10
HORIZON = 4
INDEX = np.minimum(np.add.outer(np.arange(HORIZON + 1), np.arange(TAPS)), TAPS - 1)


class Dynamics:
    """One ridge fit per pitch joint. No episode identities or task labels."""

    def __init__(self, prior=None):
        weight = 32. if prior is None else 64.
        self.gram = np.tile(weight * np.eye(TAPS), (3, 1, 1))
        self.rhs = np.zeros((3, TAPS)) if prior is None else weight * prior.copy()
        self.updates = 0

    def learn(self, taps, change):
        if taps.any():
            self.gram += taps[:, :, None] * taps[:, None, :]
            self.rhs += taps * change[:, None]
            self.updates += 1

    def fit(self):
        return np.linalg.solve(self.gram, self.rhs[..., None])[..., 0]

    def exchange(self):
        """Negative control. Swap all prior observations of two joints."""
        self.gram[[0, 1]] = self.gram[[1, 0]]
        self.rhs[[0, 1]] = self.rhs[[1, 0]]


def advance(taps, delta):
    taps[:, 1:] = taps[:, :-1].copy()
    taps[:, 0] = delta


def future(step, taps, position):
    """Position now and during four intervals with no additional increments."""
    return (step[:, -1:] * position[:, None]
            + ((step[:, INDEX] - step[:, -1:, None]) * taps[:, None]).sum(2))


def bounded(want, position, previous, origin, limit):
    """CL1528 braking on both relative and absolute room, in bus counts."""
    def capacity(room):
        return np.minimum(8., np.minimum(room, (room + 4.) // 2.))

    low = np.maximum(previous - limit, -capacity(34. + np.minimum(position, origin + position)))
    high = np.minimum(previous + limit, capacity(34. - np.maximum(position, origin + position)))
    if np.any(low > high):
        raise ValueError("No feasible step")
    return np.clip(np.floor(want + .5), low, high)


class Movement:
    """Transient command and encoder history around a persistent response."""

    def __init__(self, usual, state, origin, mode="inverse", learn=True):
        self.usual = usual.cumsum(1)
        self.state = state
        self.origin = np.array(origin, float)
        self.learn = learn
        self.mode = mode
        self.encoder = self.start = None
        self.commands = np.zeros((3, TAPS))
        self.requests = np.zeros_like(self.commands)
        self.issued = np.zeros(3)
        self.target = np.zeros(3)

    def receive(self, counts):
        q = np.array(counts, float)
        if self.encoder is None:
            self.start = q
        elif self.learn:
            self.state.learn(self.commands, q - self.encoder)
        self.encoder = q

    def write(self, delta, limit):
        if self.encoder is None:
            raise ValueError("Read before writing")
        desired = future(self.usual, self.requests, self.target)
        if self.mode == "direct":
            want = delta
        elif self.mode == "feedback":
            want = delta + .5 * (desired[:, 0] - (self.encoder - self.start))
        elif self.mode == "inverse":
            step = self.state.fit().cumsum(1)
            predicted = future(step, self.commands, self.issued)
            effect = step[:, :HORIZON]
            discrepancy = (desired - predicted)[:, 1:] + self.usual[:, :HORIZON] * delta[:, None]
            want = ((effect * discrepancy).sum(1) + .25 * delta) / ((effect**2).sum(1) + .25)
        else:
            raise ValueError(self.mode)
        applied = bounded(want, self.issued, self.commands[:, 0], self.origin, limit)
        advance(self.commands, applied)
        advance(self.requests, delta)
        self.target += delta
        self.issued += applied
        return self.origin + self.issued

    def hold(self):
        advance(self.commands, np.zeros(3))
        return self.origin + self.issued
