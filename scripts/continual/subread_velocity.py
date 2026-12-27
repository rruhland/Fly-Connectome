"""CL1887. Public sensor fit and prior readout. No environment or contact inputs."""
from dataclasses import dataclass

import numpy as np


@dataclass
class VelocityFit:
    """Streaming fit for a signed rate correction relative to observed travel."""

    product: float = 0.
    energy: float = 0.

    @property
    def estimate(self):
        return self.product / max(1., self.energy)

    def observe(self, increment, velocity):
        """A matched position change and rate in counts per control interval."""
        d, v = np.asarray(increment, float), np.asarray(velocity, float)
        if d.shape != (3,) or v.shape != (3,) or not (np.isfinite(d).all() and np.isfinite(v).all()):
            raise ValueError("Expected three finite pitch readings")
        self.product += float(d @ (v-d))
        self.energy += float(d @ d)
        return self.estimate


def observe(positions, rates):
    """Reconstruct a completed prefix, returning one estimate after each receipt."""
    q, v = np.asarray(positions, float), np.asarray(rates, float)
    if q.ndim != 2 or v.ndim != 2 or len(q) != len(v)+1 or q.shape[1] != 3 or v.shape[1] != 3:
        raise ValueError("Expected one initial position plus matched receipts")
    fit = VelocityFit()
    return np.array([fit.observe(d, r) for d, r in zip(np.diff(q, axis=0), v, strict=True)])


def classify(value, means):
    """Fixed prototypes ordered base, ahead, behind. Ties favor the first class."""
    centers = np.asarray(means, float)
    score = np.asarray(value, float)
    if centers.shape != (3,) or not np.isfinite(centers).all() or not np.isfinite(score).all():
        raise ValueError("Expected three finite prior means and a finite score")
    return np.abs(score[..., None]-centers).argmin(axis=-1)
