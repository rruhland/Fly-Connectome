"""Offline trials of recovery timing when the opening lift is delayed."""
import numpy as np

from .bounce_rebound import Rebound
from .bounce_pitch import PITCH


class Recall(Rebound):
    """Borrow drive from this learner's own opening on a sluggish return."""
    def __init__(self,window,follow,center,clock,rule):
        super().__init__(window,follow,center,clock)
        self.rule = rule
        self.lift = np.zeros(3)
        self.adjusted = 0

    def __call__(self,action,offset,stride,weight):
        base = super().__call__(action,offset,stride,weight)
        elapsed = self.clock()-self.start_time
        if elapsed<.085:
            self.lift = np.minimum(self.lift,base[PITCH])
        if (elapsed<.185 or elapsed>.44 or not self.follow.seen or
                self.peak>=.12 or (self.cross is not None and self.cross<=self.clock())):
            return base
        fraction = float(np.clip((.12-self.peak)/.06,0.,1.))
        if self.rule=="wrist":
            fraction *= np.array([0.,0.,1.])
        elif self.rule=="gentle":
            fraction *= .5
        elif self.rule=="brief" and elapsed>.265:
            return base
        elif self.rule in ("select","reverse"):
            responsiveness = (self.window.speeds[:4].mean(axis=0)*self.window.response_weights()).sum(axis=0)
            fraction *= np.clip(responsiveness/.035,0.,1.)
            if self.rule=="reverse":
                fraction = np.roll(fraction,1)
        changed = base.copy()
        changed[PITCH] += fraction*np.minimum(self.lift-base[PITCH],0.)
        self.adjusted += 1
        return changed


class Opening(Rebound):
    """Expose more of the existing step range for an initial upward command."""
    def __init__(self,window,follow,center,clock,rule):
        super().__init__(window,follow,center,clock)
        self.rule = rule
        self.adjusted = None

    def __call__(self,action,offset,stride,weight):
        opening = self.start_time is None
        base = super().__call__(action,offset,stride,weight)
        if not opening:
            return base
        axis = np.ones(3)
        if self.rule=="wrist":
            axis[:2] = 0.
        if self.rule=="upper":
            axis[2] = 0.
        if self.rule=="relative":
            axis *= 1.-weight
        if self.rule=="local":
            speed = (self.window.speeds[:3].mean(axis=0)*self.window.response_weights()).sum(axis=0)
            axis *= np.clip((.05-speed)/.04,0.,1.)
        gain = 1. if self.rule=="light" else 3.
        out = base.copy()
        out[PITCH] += gain*axis*np.minimum(base[PITCH],0.)
        self.adjusted = axis.tolist()
        return out


class Sluggish(Rebound):
    """Change only the first recovery and only after seeing the opening response."""
    def __init__(self,window,follow,center,clock,rule):
        super().__init__(window,follow,center,clock)
        self.rule = rule
        self.adjusted = None

    def __call__(self,action,offset,stride,weight):
        if (self.start is not None and self.adjusted is None
                and self.clock()>=self.start):
            self.adjusted = self.peak
            self.delay = {"later":.05,"latest":.10,"early_end":0.}.get(self.rule,0.)
            self.duration = {"early_end":.04,"skip":0.}.get(self.rule,.10)
            if self.rule=="relative":
                self.delay = .10*float(np.clip((.13-self.peak)/.08,0.,1.))
            if self.rule=="light":
                self.gain = .25
        return super().__call__(action,offset,stride,weight)
