"""CL1455. Scalar response to a projected pitch write, using public receipts only."""

import numpy as np

INTERVAL = 1000 / 30
GENERIC = np.array([0., .25, .5, .25, 0., 0., 0., 0.])
PRECISION = 16.  # squared mm of design energy
DELAYS = (-1, 0, 1, 2)


def basis(age_ms):
    """Coefficients of a step response with piecewise constant velocity."""
    return np.clip(np.asarray(age_ms)[..., None] / INTERVAL - np.arange(len(GENERIC)), 0., 1.)


def pulse(weights, change_mm, endpoints_ms, width_ms=INTERVAL):
    """Signed interval velocity differences (mm/s) for a one-write change."""
    t = np.asarray(endpoints_ms, float)
    if t.ndim != 1 or len(t) < 2 or t[0] != 0 or min(np.diff(t)) <= 0 or width_ms <= 0:
        raise ValueError('Expected increasing times from zero and positive write width')
    displacement = change_mm * ((basis(t) - basis(t - width_ms)) @ weights)
    return 1000 * np.diff(displacement) / np.diff(t)


def shifted(shape, delays=DELAYS):
    """Translate one response, accumulating excess in the boundary bins."""
    centers = np.zeros((len(delays), len(GENERIC)))
    for row, d in zip(centers, delays, strict=True):
        np.add.at(row, np.clip(np.arange(len(row)) + d, 0, len(row) - 1), shape)
    return centers


class Response:
    """Sufficient statistics for one body. Relative command and read origins can differ."""

    def __init__(self):
        self.gram = np.zeros((len(GENERIC), len(GENERIC)))
        self.rhs = np.zeros_like(GENERIC)
        self.begin()

    def begin(self):
        self.writes = []
        self.previous = None
        self.last = 0.

    def tick(self, time_ms, measured_mm, target_mm, applied_ms=None):
        """Close the preceding interval, then queue the newly issued reference."""
        applied = time_ms if applied_ms is None else applied_ms
        if not all(map(np.isfinite, (time_ms, measured_mm, target_mm, applied))) or applied < time_ms:
            raise ValueError('Expected finite measurements and a nonnegative write delay')
        if self.previous is not None:
            past, height, ack = self.previous
            if time_ms <= ack:
                raise ValueError('Expected a read after the preceding write')
            if self.writes:
                stamps, increments = np.asarray(self.writes).T
                x = increments @ (basis(time_ms - stamps) - basis(past - stamps))
                self.gram += np.outer(x, x)
                self.rhs += x * (measured_mm - height)
                self.writes = [(t, d) for t, d in self.writes if time_ms - t < len(GENERIC) * INTERVAL]
        if target_mm != self.last:
            self.writes.append((applied, target_mm - self.last))
        self.previous = time_ms, measured_mm, applied
        self.last = target_mm

    def infer(self, shape=GENERIC, delays=DELAYS):
        """Posterior mean and delay probabilities for unit Gaussian read noise."""
        centers = shifted(shape, delays)
        residual = self.rhs - centers @ self.gram
        adjustment = np.linalg.solve(self.gram + PRECISION * np.eye(len(GENERIC)), residual.T).T
        # Integrate out the response around each center. Determinant and
        # squared observations are common across the equal-precision priors.
        evidence = centers @ self.rhs - .5 * np.sum(
            centers * (centers @ self.gram) - residual * adjustment, axis=1)
        weights = np.exp(evidence - evidence.max())
        weights /= weights.sum()
        return weights @ (centers + adjustment), weights
