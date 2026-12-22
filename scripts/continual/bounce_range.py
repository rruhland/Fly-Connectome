"""Use lateral continuity to resolve uncertain stereo depth near the blade."""
from collections import deque

import numpy as np

from .bounce_wrist import centroid


class Range:
    """Condition on disagreement with the real, fixed-camera observation.

    The wrist mark can be interpolated from opposite sides of a reversal.
    A short lateral extrapolation supplies range only when the nominal
    stereo estimate misses the fixed ray unusually far on approach.
    """
    def __init__(self,lens,center,*,adaptive=True):
        self.lens,self.center = lens,np.asarray(center)
        self.errors = deque(maxlen=40)
        self.track = deque(maxlen=2)
        self.last = None
        self.adaptive = adaptive
        self.changes = 0

    def threshold(self):
        if self.adaptive and len(self.errors)>=4:
            return max(.0008,3*float(np.median(self.errors)))
        return .0015

    def observe(self,t,p,marks):
        if not np.isfinite(t) or (self.last is not None and t<=self.last):
            raise ValueError("Expected increasing exposure times")
        self.last = t
        if p is None or any(mark is None for mark in marks):
            self.track.clear()
            return p
        p = np.asarray(p,float)
        if p.shape!=(3,) or not np.isfinite(p).all():
            raise ValueError("Expected finite stereo coordinates")
        ray = self.lens.ray(centroid(self.lens,marks[0]))
        offset = p-self.lens.origin
        error = np.linalg.norm(offset-ray*(ray@offset))
        if p[2]-self.center[2] > .075:
            self.errors.append(error)
        elif len(self.track)==2 and error>self.threshold():
            p = self.adjust(t,p,ray)
        self.track.append((t,p.copy()))
        return p

    def adjust(self,t,p,ray):
        (s,a),(u,b) = self.track
        if not (.02<=u-s<=.08 and .02<=t-u<=.08 and b[2]<a[2]):
            return p
        v = (b[:2]-a[:2])/(u-s)
        side = ray[:2]
        if side@side < .20 or np.linalg.norm(v) > .65:
            return p
        predicted = b[:2]+(t-u)*v
        distance = (predicted-self.lens.origin[:2])@side/(side@side)
        point = self.lens.origin+distance*ray
        if distance<=0 or np.linalg.norm(point-p)>.055:
            return p
        self.changes += 1
        return point
