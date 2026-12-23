"""Forecast pitch drift from measured joints and the response bank after a rise."""
import numpy as np

from .bounce_pitch import PITCH
from .bounce_unwind import Early
from .bounce_rebound import Rebound


def anticipate(window,target,mode):
    """Estimate summed pitch travel in degrees from the loaded pose."""
    measured = window.measured
    if mode=="observed":
        return measured.sum()
    if mode=="target":
        return np.degrees((target-window.home)[PITCH]).sum()
    steps = 5 if mode=="far" else 3
    displacement = window.paths(target,steps)[-1]
    weights = window.response_weights()
    return measured.sum()+(weights*displacement).sum()


class Trim(Early):
    """Test a bounded extra correction to pitch after visible upward motion."""
    def __init__(self,window,follow,center,clock,mode="relative"):
        super().__init__(window,follow,center,clock,fixed=True)
        self.rule = mode
        self.corrected = 0

    def __call__(self,action,offset,stride,weight):
        base = super().__call__(action,offset,stride,weight)
        if not self.follow.seen:
            return base
        target = self.window.home+offset+stride*base
        pitch = anticipate(self.window,target,self.rule)
        gain = {"soft":.25,"strong":1.}.get(self.rule,.5)
        correction = np.clip(gain*(1.5*np.tanh(pitch/1.5)-pitch)/3.,-.75,.75)
        out = base.copy()
        out[PITCH] += np.deg2rad(correction)/stride[PITCH]
        self.corrected += int(abs(correction)>.044)
        return out


class ResetFlight(Rebound):
    """Offline ablations of the feedback source, threshold and timing."""
    def __init__(self,window,follow,center,clock,mode):
        super().__init__(window,follow,center,clock)
        self.rule = mode
        self.shift = {"early":-.033,"later":.033}.get(mode,0.)
        self.duration_s = {"short":.06,"long":.125}.get(mode,.09)

    def fraction(self,weight):
        if self.rule=="proven":
            return .85 if weight else 0.
        if self.rule=="binary":
            return .85 if self.peak>.05 else 0.
        if self.rule in ("current","gentle","weak"):
            low = .02 if self.rule=="weak" else .05
            gain = .425 if self.rule=="gentle" else .85
            return gain*float(np.clip((self.peak-low)/.08,0.,1.))
        if self.rule not in ("relative","early","later","short","long","always"):
            raise ValueError("Unknown pitch recovery comparison")
        return .85
