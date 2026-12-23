"""Adapt a later lift to the opening of the same attempt."""
import numpy as np

from .bounce_pitch import PITCH
from .bounce_rebound import Rebound


class Reuse(Rebound):
    """Retain each axis's largest acknowledged upward step before recovery.

    Never carry a step across drops. The peak uses measured motion, while
    the increment history uses changes of verified joint references only.
    """
    def __init__(self,window,follow,center,clock,*,conditional=True):
        super().__init__(window,follow,center,clock)
        self.conditional = conditional
        self.lift = np.zeros(3)
        self.previous = None
        self.reused = []

    def ascent(self):
        return self.follow.seen

    def __call__(self,action,offset,stride,weight):
        base = super().__call__(action,offset,stride,weight)
        now = self.clock()
        elapsed = now-self.start_time
        if self.previous is not None:
            # This exchange reads the previous rounded target. Do not
            # include a reversal from the first recovery interval.
            change = (offset[PITCH]-self.previous)/stride[PITCH]
            self.lift = np.minimum(self.lift,change)
        self.previous = offset[PITCH].copy() if elapsed<.085 else None
        if ((self.conditional and weight>0.) or not .185<=elapsed<=.44
                or not self.ascent() or self.peak>=.12
                or (self.cross is not None and self.cross<=now)):
            return base
        fraction = float(np.clip((.12-self.peak)/.06,0.,1.))
        delta = np.where(self.lift<0.,np.minimum(self.lift-base[PITCH],0.),0.)
        if not delta.any():
            return base
        self.reused.append(round(1000*elapsed))
        result = base.copy()
        result[PITCH] += fraction*delta
        return result
