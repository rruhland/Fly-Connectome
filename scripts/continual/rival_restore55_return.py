"""CL2055. Fixed withdrawal comparator for stock ordinary-rate streams."""
import numpy as np


def begin(branch, pending, limits, home):
    """Pass the current public movement type and pending renewal at each cue.

    No withdrawal on a wait or opening. A missing cue leaves control unchanged.
    """
    if branch not in ("rejoin", "high_rejoin") or pending is not None:
        return None
    return Withdrawal(limits, home)


class Withdrawal:
    def __init__(self, limits, home):
        self.stride, self.lo, self.hi = np.asarray(limits)[:, :5]
        self.target = np.array(home[:5], dtype=float)
        self.k = 0

    def step(self, ordinary, ref, stock):
        """Call after stock bookkeeping. Supply the original ordinary rate first."""
        k = self.k
        self.k += 1
        if k >= 46:
            return stock
        u = np.asarray(ordinary)
        gap = (self.target-np.asarray(ref)[:5])/self.stride
        self.target = np.clip(self.target+self.stride*u, self.lo, self.hi)
        return np.clip(u+np.clip(.2*gap, -.4, .4), -.8, .8)
