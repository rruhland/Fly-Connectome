"""Causal optical rate conversion. Retain source times and separate readout."""
from collections import deque

import numpy as np


class Clock:
    def __init__(self):
        self.samples = deque(maxlen=4)
        self.projected = 0
        self.last = None

    def capture(self, t, point):
        if not np.isfinite(t) or (self.last is not None and t <= self.last):
            raise ValueError("Out-of-order optical sample")
        self.last = t
        if point is None:
            self.samples.clear()
            return
        p = np.asarray(point,float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("Invalid optical sample")
        if self.samples:
            last_t,last = self.samples[-1]
            if t-last_t > .1:
                self.samples.clear()
            elif len(self.samples)>=2:
                prev_t,prev = self.samples[-2]
                if (p[2]-last[2])/(t-last_t)-(last[2]-prev[2])/(last_t-prev_t) > .65:
                    self.samples.clear()
        self.samples.append((t,p.copy()))

    def read(self, t, project):
        if not self.samples:
            return None
        stamp, p = self.samples[-1]
        lag = t-stamp
        if lag < -1.e-8 or lag > .09:
            return None
        if not project or len(self.samples)<2 or lag < 1.e-8:
            return p.copy()
        times, positions = zip(*self.samples)
        dt = np.asarray(times)-stamp
        a = np.array([0.,0.,-9.81])
        velocity = dt @ (np.array(positions)-p-.5*dt[:,None]**2*a)/(dt@dt)
        self.projected += 1
        return p+lag*velocity+.5*lag**2*a
