"""CL2011. Public response-dependent rate adjustment after completed offers."""
import numpy as np

from . import edge_return as previous
from . import edge_return_session as control

WIDTH = 10
DIM = 3*WIDTH


def strength(memory):
    """Guarded confidence and earlier visible rebound and body timing."""
    level, _, timing, trust = np.asarray(memory).T
    return trust*((.69-level)/.045).clip(0., 1.)*((.65-timing)/.85).clip(0., 1.)


def initial():
    weights = np.zeros((3, WIDTH))
    weights[0, 0] = -2.
    return weights.ravel()


def correction(weights, state, ref, rate, q, dq, gap, speed, proposal):
    # Weight approaching movement near the previous resting position more.
    at_home = np.exp(-np.sum(ref*ref, axis=1)/365.)
    h = ((gap-.06)/.08).clip(-1., 1.25)
    v = (speed/1.3).clip(-1.25, 1.25)
    early = at_home*(-2.*v).clip(0., 1.)
    shared = np.stack((early, early*h, early*v, h, v, np.ones_like(v)), axis=1)
    joint = np.stack([ref/32., (ref-q)/14., dq/5., (proposal-rate)/4.], axis=2)
    w = np.asarray(weights).reshape(-1, 3, WIDTH)
    residual = (w[:, :, :6]*shared[:, None]).sum(axis=2)+(w[:, :, 6:]*joint).sum(axis=2)
    return strength(state)[:, None]*residual.clip(-4., 4.)


class Frame(previous.Frame):
    def __init__(self, n, adjustment, memory):
        super().__init__(n, "follow")
        self.adjustment = np.asarray(adjustment, dtype=float)
        self.memory = np.asarray(memory, dtype=float)
        if (self.adjustment.shape not in ((DIM,), (n,DIM)) or self.memory.shape!=(n,4)
                or not all(np.isfinite(x).all() for x in (self.adjustment, self.memory))):
            raise ValueError("Expected acquired adjustment and public response estimates")

    def rates(self, w, ref, rate, q, dq, gap, speed, goal, active):
        original = super().rates(w, ref, rate, q, dq, gap, speed, goal, active)
        change = correction(self.adjustment, self.memory, ref, rate, q, dq, gap, speed, original)
        wanted = previous.rates.bound(original+change, ref, rate)
        step = np.where(active[:, None], wanted, 0.)
        # Keep only shifts that still survive the direct rate adjustment.
        retained = np.clip(self.last+step-original, np.minimum(self.last,0.), np.maximum(self.last,0.))
        self.center += retained-self.last
        self.last = retained
        return step


class Session(control.Session):
    def __init__(self, weights, steering, state, adjustment, *, empty=None):
        super().__init__(weights, steering, state, empty=empty)
        self.frame = Frame(1, adjustment, self.state[None])
