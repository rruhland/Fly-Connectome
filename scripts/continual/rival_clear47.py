"""CL2047. Supplement the optical guard with measured support under lag."""
import numpy as np
from . import rival_floor_hold as stock

DIRECTION = np.array([0., -1.65, -1.90, -1.06, 0.])


class Support:
    def __init__(self, model, limits, previous, role="rim"):
        self.base = stock.controller(model, limits, previous, role)
        self.lift = 0.
        self.velocity = 0.
        self.offset = np.zeros(5)

    def issue(self, q, ref, requested):
        q, ref = np.asarray(q)[:5], np.asarray(ref)[:5]
        base = self.base
        delta = q-base.previous
        actual, projected, wanted = stock.first.gap(
            base.body.pose(np.stack([q, q+delta, ref])), base.shift)
        # Do not ascribe the supplementary offset to the previous reference.
        ordinary_ref = ref-self.offset
        u = base.issue(q, ordinary_ref, requested)
        lag = np.clip((wanted-actual)/.004, 0., 1.)
        wanted = .68*lag*stock.first.support(.006-min(projected,actual), .002)
        rate = np.clip(min(.005, wanted)-self.lift, -.0008, .002)
        self.velocity += np.clip(rate-self.velocity, -.0012, .0012)
        self.lift = np.clip(self.lift+self.velocity, 0., .005)
        if self.lift == 0. and not self.offset.any():
            return u
        original = np.clip(ordinary_ref+base.step*u, base.lo, base.hi)
        raised = np.clip(original+self.lift*DIRECTION, base.lo, base.hi)
        now = np.clip((raised-ref)/base.step, -.8, .8)
        self.offset = np.clip(ref+base.step*now,base.lo,base.hi)-original
        self.offset[abs(self.offset) < 1.e-12] = 0.
        return now
