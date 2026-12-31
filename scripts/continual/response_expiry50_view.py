"""CL2050. Public side projection with an empirical post-trigger exposure schedule."""
import numpy as np
from . import response_expiry50_sensor as evidence
from .edge_return_practice import Side


class Empirical(Side):
    def __init__(self, drops, start, errors, choices):
        super().__init__(drops, start, errors)
        self.draw = choices
        self.age = choices.start.copy()
        self.table = evidence.tables()[0]
        self.dt = np.zeros(len(start))

    def read(self, t):
        past = self.active.copy()
        locked = self.live.copy()
        h, s, x, velocity, offset = self.gap, self.speed, self.x, self.velocity, self.offset
        missing = self.since.copy()
        g, v, on, _, _, fresh = super().read(t)
        on &= self.since <= 3
        kind, index = evidence.buckets(self.age, h, s)
        available, age, span = self.table[kind, index, self.draw.choice[:, t]].T
        delay = np.rint((age+self.draw.exposure)*600.).astype(int).clip(0, 60)
        gap = np.rint(self.frames[self.lanes, 60-delay]+self.draw.residual[:, t])*self.scale
        lateral = self.horizontal[self.lanes, 60-delay]
        right, side = np.rint(lateral.T+self.errors[:, t])*self.scale
        good = ((available > 0.) & np.isfinite(gap) & (gap > -.005) & (gap < .31)
                & np.isfinite(side) & np.isfinite(right))
        elapsed = self.age+evidence.STEP
        dt = elapsed-age
        dt = np.where((dt >= .010) & (dt <= .100), dt, span)
        safe = np.where(good, dt, 1.)
        self.gap = np.where(past, np.where(good, gap, h), g)
        self.speed = np.where(past, np.where(good, (gap-h)/safe, s), v)
        self.x = np.where(past, np.where(good, right, x), self.x)
        self.offset = np.where(past, np.where(good, side, offset), self.offset)
        self.velocity = np.where(past, np.where(good, (right-x)/safe, velocity), self.velocity)
        self.age = np.where(past, np.where(good, age, elapsed), self.draw.start)
        self.since = np.where(past, np.where(good, 0, missing+1), self.since)
        self.dt = np.where(good & past, dt, 0.)
        self.active = np.where(past, self.age <= .1667, on & ~locked)
        return self.gap, self.speed, self.active, self.offset, self.velocity, np.where(past, good, fresh)


def interval_counts(active, fresh, elapsed):
    """Count accepted and repeated next reads without the initial cue."""
    n = len(active)
    seen = np.zeros(n, bool)
    length = np.zeros(n, int)
    count = np.zeros((n, 7))
    for k in range(active.shape[1]):
        on = active[:, k]
        new = fresh[:, k] & on & seen
        count[:, 0] += new
        count[:, 1] += new*elapsed[:, k]
        for index in range(4):
            count[:, 2+index] += new & (np.minimum(length, 3) == index)
        seen |= on
        length = np.where(on & ~fresh[:, k], length+1, length)
        length[new] = 0
    count[:, -1] = length
    return count
