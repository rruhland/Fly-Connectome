"""CL1427. Estimate motion from commands, measured state and activation history.

Expects nominal 30 Hz, three pitch angles in degrees. The reference for
commands is the target at activation. The reference for measurements is the
first encoder reading. No action or stillness decision is made here.
"""
import numpy as np
from scipy.linalg import solve_triangular

from .cross_axis import STEP


class OnsetResponse:
    """Online kernel ridge regression via incremental Cholesky factorization.

    Store only settled training pairs, plus one outstanding prediction. A
    bounded study budget avoids accidental unbounded growth of the factor.
    """

    def __init__(self, prior, *, startup=True, zero_mean=False, budget=1024):
        if type(budget) is not int or budget < 1:
            raise ValueError("Expected a positive training budget")
        self.mean = np.array(prior["mean"], float).reshape(3, 8)
        if zero_mean:
            self.mean.fill(0.)
        p = np.array(prior["P"], float).reshape(3, 8, 3, 8)
        self.covariance = np.stack([p[j, :, j, :] for j in range(3)]) * STEP**2
        self.startup = startup
        self.n = 0
        self.taps = np.empty((budget, 3, 8))
        self.state = np.empty((budget, 3, 4))
        self.index = np.empty(budget, int)
        self.opening = np.empty((budget, 4, 3))
        self.factor = np.empty((3, budget, budget))
        self.whitened = np.empty((3, budget))
        self.reset()

    def reset(self):
        """Clear the unfinished movement only. Keep all completed lessons."""
        self.i = 0
        self.commands = np.zeros((3, 8))
        self.moves = np.zeros((3, 2))
        self.prefix = np.zeros((4, 3))
        self.u = np.zeros(3)
        self.q = np.zeros(3)
        self.pending = None

    def _kernel(self, state):
        # Compute only the new border of K + I. All units are encoder counts.
        proj = np.einsum("aij,aj->ai", self.covariance, self.commands)
        diag = 1. + 1.5**2 + np.sum(proj * self.commands, axis=1)
        cross = np.einsum("naj,aj->an", self.taps[:self.n], proj)
        d = self.state[:self.n] - state
        cross += 1.5**2 * np.exp(-np.einsum("naj,naj->an", d, d) / (2 * 6**2))
        if self.startup and self.i < 8:
            diag += 3.**2
            match = self.index[:self.n] == self.i
            dist = self.opening[:self.n][match] - self.prefix
            rms2 = np.sum(dist**2, axis=(1, 2)) / (3 * min(4, self.i + 1))
            cross[:, match] += 3.**2 * np.exp(-rms2 / (2 * 6**2))
        return cross, diag

    def predict(self, target):
        """Issue a forecast in degrees, before the next reading is known."""
        if self.pending is not None:
            raise ValueError("Previous prediction needs a reading or reset")
        u = self._counts(target)
        du = u - self.u
        state = np.column_stack((self.u - self.q, self.moves, du))
        self.commands[:, 1:] = self.commands[:, :-1].copy()
        self.commands[:, 0] = du
        self.u = u
        if self.i < 4:
            self.prefix[self.i] = u
        n = self.n
        cross, diag = self._kernel(state)
        z = np.empty_like(cross)
        if n:
            for j in range(3):
                z[j] = solve_triangular(self.factor[j, :n, :n], cross[j],
                                        lower=True, check_finite=False)
        pivot = np.sqrt(diag - np.sum(z**2, axis=1))
        pred = np.sum(self.commands * self.mean, axis=1) + np.sum(z * self.whitened[:, :n], axis=1)
        self.pending = (state, z, pivot, pred)
        return pred * STEP

    @staticmethod
    def _counts(angles):
        v = np.asarray(angles, float)
        if v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError("Expected three finite pitch angles")
        return v / STEP

    def observe(self, reading, *, learn=True):
        """Complete the last prediction. Even frozen models observe movement."""
        if self.pending is None:
            raise ValueError("No pending forecast")
        q = self._counts(reading)
        delta = q - self.q
        if learn:
            n = self.n
            if n >= len(self.index):
                raise ValueError("Training budget exhausted")
            state, z, pivot, pred = self.pending
            self.index[n] = self.i
            self.taps[n] = self.commands
            self.state[n] = state
            self.opening[n] = self.prefix
            self.factor[:, n, :n] = z
            self.factor[:, n, n] = pivot
            self.whitened[:, n] = (delta - pred) / pivot
            self.n += 1
        self.moves[:, 1] = self.moves[:, 0]
        self.moves[:, 0] = delta
        self.q = q
        self.i += 1
        self.pending = None

    def replay(self, tape, *, learn=True):
        """Score a complete activation from a public time, command, reading tape."""
        if len(tape) < 2 or np.any(tape[0][2]) or tape[0][0] != 0:
            raise ValueError("Need relative time and encoders starting at zero")
        if not np.all((20 <= (dt := np.diff([t[0] for t in tape]))) & (dt <= 50)):
            raise ValueError("Expected uninterrupted 20–50 ms intervals")
        if learn and self.n + len(tape) - 1 > len(self.index):
            raise ValueError("Training budget exhausted")
        self.reset()
        forecasts = []
        for i in range(len(tape) - 1):
            forecasts.append(self.predict(tape[i][1]))
            self.observe(tape[i+1][2], learn=learn)
        return np.array(forecasts)
