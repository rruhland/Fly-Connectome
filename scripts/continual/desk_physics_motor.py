"""CL1978. Direct pitch rates from side marks and measured bodies, no simulator."""
import numpy as np

from . import field_rates as rates

EXTRA = 4
DIM = rates.DIM + 3*EXTRA


def extend(prior):
    return np.pad(np.asarray(prior), (0, DIM-rates.DIM))


class Drift:
    """One public image memory per stationary start. No phase or contact input."""
    def __init__(self, n, mode="normal"):
        if mode not in ("normal", "blind", "reverse"):
            raise ValueError(mode)
        self.sign = {"normal": 1., "blind": 0., "reverse": -1.}[mode]
        self.change = np.zeros(n)

    def read(self, offset, speed, fresh):
        sample = np.clip(speed/.18, -1.6, 1.6)
        self.change = np.where(fresh, .52*self.change + .48*sample, self.change)
        return self.sign*np.column_stack([np.clip(offset/.04, -1.6, 1.6), self.change])


def action(w, ref, rate, q, dq, gap, speed, drift):
    """Issue counts from the same bounded recurrent state as CL1956."""
    x = rates.basis(ref, rate, q, dq, gap, speed)
    position, change = drift.T
    near = np.clip((gap-.065)/.1, -1., 1.5)
    vertical = np.clip(speed/1.4, -1.5, 1.5)
    projected = position+.55*change
    add = np.column_stack([position, change, projected*near, projected*vertical])
    prior = w[..., :rates.DIM].reshape(-1, 3, rates.WIDTH)
    feedback = w[..., rates.DIM:].reshape(-1, 3, EXTRA)
    desired = np.sum(prior*x, axis=-1)+np.sum(feedback*add[:, None, :], axis=-1)
    return rates.bound(desired, ref, rate)
