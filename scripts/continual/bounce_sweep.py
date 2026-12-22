"""Track a changing table bearing after subtracting encoder-predicted blade motion."""
from dataclasses import replace

import numpy as np

from .bounce_pan import Pan, align


class Sweep(Pan):
    def __init__(self,base):
        super().__init__(base)
        self.previous = self.velocity = None
        self.tracking = False
        self.followed = 0

    def observe(self,t,pose,mark):
        if not np.isfinite(t):
            raise ValueError("Expected a capture time")
        if mark is None:
            self.previous = self.velocity = None
            self.pending = None
            return None if self.tracking else self.current
        point = pose[:3]+.006*pose[3:]
        xy = np.asarray(mark,float)
        if xy.shape!=(2,) or not np.isfinite(xy).all():
            raise ValueError("Expected a blade center")
        lens = self.base
        residual = xy-lens.project(point)
        last,self.previous = self.previous,(t,residual)
        old,self.velocity = self.velocity,None
        if last is not None and .015<=t-last[0]<=.115:
            self.velocity = (residual-last[1])*(.05/(t-last[0]))
        v = self.velocity
        if v is not None and old is not None:
            a,b = np.linalg.norm(old),np.linalg.norm(v)
            # Reject a lone bad observation and its opposite-signed return.
            moving = (min(a,b)>1.25 and a+b>4 and max(a,b)<.065*lens.focal
                      and old@v>.8*a*b and max(a,b)<4*min(a,b))
            slowing = self.tracking and b<=1.25
            if moving or slowing:
                ray = lens.rotation@(point-lens.origin)
                ray /= np.linalg.norm(ray)
                target = np.r_[xy-lens.center,lens.focal]
                target /= np.linalg.norm(target)
                if ray@target>=.85:
                    change = float(np.linalg.norm(xy-self.current.project(point)))
                    self.current = replace(lens,rotation=align(ray,target)@lens.rotation)
                    self.pending = None
                    self.tracking = moving
                    self.followed += 1
                    self.updates.append((float(t),change))
                    return self.current
        result = super().observe(t,pose,mark)
        if result is not None:
            self.tracking = False
        return result
