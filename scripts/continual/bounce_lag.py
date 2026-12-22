"""Infer excess joint response lag using the table's public impulse response."""
from collections import deque

import numpy as np

from .bounce_body import vector

WIDTH = 12
DELAYS = np.arange(4) * 2


def impulse(episodes, prior=None):
    """Fit 60 Hz reference increments to 30 Hz changes in measured angles."""
    gram = np.eye(WIDTH)*.001
    rhs = np.zeros(WIDTH) if prior is None else gram @ prior
    count = 0
    for episode in episodes:
        history = deque(np.zeros((WIDTH, 5)), maxlen=WIDTH)
        for state, increment, motion in episode:
            history.appendleft(state.recent)
            history.appendleft(increment)
            x = np.asarray(history)
            gram += x @ x.T
            rhs += x @ motion
            count += 1
    if not count:
        raise ValueError("No table transitions")
    return np.linalg.solve(gram, rhs)


class Lag:
    """Predict encoder changes using issued increments only. Radians throughout."""
    def __init__(self, kernel, *, wrong=False):
        self.kernel = np.asarray(kernel, dtype=float).copy()
        if self.kernel.shape != (WIDTH,) or not np.isfinite(self.kernel).all():
            raise ValueError("Expected a finite response kernel")
        self.wrong = wrong
        self.reset()

    def reset(self):
        self.history = np.zeros((WIDTH + DELAYS[-1], 5))
        self.cost = np.zeros(len(DELAYS))
        self.previous = None
        self.pending = False
        self.n = 0

    @property
    def lead(self):
        # A prior for the original apparatus until motion separates the fits.
        cost = self.cost + .6*DELAYS
        mass = np.exp(cost.min()-cost)
        return float(mass @ DELAYS / mass.sum())

    def observe(self, q):
        q = vector(q)
        if self.previous is not None:
            if not self.pending:
                raise ValueError("Missing issued action")
            measured = q-self.previous
            expected = np.stack([self.kernel @ self.history[k:k+WIDTH] for k in DELAYS])
            # Clip individual residuals to limit a single impact's influence.
            errors = np.minimum(np.abs(expected-measured)/.004, 4).sum(axis=1)
            self.cost = .92*self.cost + errors - errors.min()
            self.n += 1
        self.previous = q
        self.pending = False
        return self.lead

    def commit(self, issued):
        if self.previous is None or self.pending:
            raise ValueError("Sample before committing an issued action")
        issued = vector(issued)
        self.history[2:] = self.history[:-2].copy()
        self.history[1] = 0.
        self.history[0] = np.roll(issued, 1) if self.wrong else issued
        self.pending = True


def compensate(player, lead, *, taper=False):
    """Change the inverse's read horizon only, preserving optical event times."""
    read = player.read

    def earlier(q):
        deadline = player.deadline
        shift = lead()
        if taper:
            shift = min(shift, max(0., deadline-player.tick-2))
        player.deadline -= shift
        try:
            return read(q)
        finally:
            player.deadline = deadline

    player.read = earlier
