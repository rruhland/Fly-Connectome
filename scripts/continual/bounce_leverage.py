"""Pitch allocation from expected vertical response to a virtual step."""
import numpy as np

from .bounce_pitch import PITCH, project


def shares(window,mode):
    """Allocate the pitch residual using mean vertical speed over four ticks."""
    speed = window.speeds[:4].mean(axis=0)
    if mode=="fixed":
        rise = speed.mean(axis=0)
    else:
        weights = window.response_weights()
        if mode=="rotated":
            weights = np.roll(weights,1,axis=1)
        elif mode not in ("weak","strong"):
            raise ValueError("Unknown pitch allocation")
        rise = (weights*speed).sum(axis=0)
    logits = rise/(.025 if mode=="strong" else -.025)
    mass = np.exp(logits-logits.max())
    return mass/mass.sum()


def distribute(action,offset,stride,weight,allocation):
    """Preserve total pitch change before the controller's usual axis limits."""
    base = project(action,offset,stride,weight)
    if not weight:
        return base
    correction = (base[PITCH]-action[PITCH])*stride[PITCH]
    base[PITCH] += (allocation*correction.sum()-correction)/stride[PITCH]
    return base


class Allocation:
    """Redistribute only on observed follow-up flights in the Ready profile."""
    def __init__(self,window,follow,mode="weak",phase="after"):
        if window is None or follow is None or phase not in ("after","before","all"):
            raise ValueError("Expected a response window, flight clock and pitch phase")
        self.window,self.follow = window,follow
        self.mode,self.phase = mode,phase
        self.total = np.zeros(3)
        self.count = 0

    def __call__(self,action,offset,stride,weight):
        if not weight or (self.phase=="before" and self.follow.seen) or (
                self.phase=="after" and not self.follow.seen):
            return project(action,offset,stride,weight)
        allocation = shares(self.window,self.mode)
        self.total += allocation
        self.count += 1
        return distribute(action,offset,stride,weight,allocation)

    def mean(self):
        return (self.total/self.count).round(4).tolist() if self.count else None
