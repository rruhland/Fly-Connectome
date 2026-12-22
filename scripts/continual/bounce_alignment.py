"""Measure the learned part of a CL646 command on two public state histories."""
import numpy as np

from .bounce_body import UNIT


def correction(learner,goal,velocity,remaining):
    """Return just the update relative to the table command, before clipping.

    A CL646 command interpolates consecutive horizons. Only even horizons
    have new motor data. At most one term differs from the table prior.
    """
    t = float(np.clip(remaining,2.,len(learner.model.gram)))
    even = 2*int((t+1)//2)
    mix = 1-abs(even-t)
    if mix==0 or learner.start is None:
        return np.zeros((2,5))
    i = even//2-1
    weight = learner.weights()[i]
    if weight==0:
        return np.zeros((2,5))
    delta = mix*weight*(learner.original(even)-learner.prior[i])
    aim = goal+(t-remaining)*velocity
    def query(state):
        x = np.vstack(((aim-state[0])/(learner.stride*t),velocity/learner.stride,state[1:]))
        return delta@x
    return np.stack((query(learner.model.state),query(learner.start)))


class Alignment:
    """Read-only by default. A non-send step never constitutes a motor command."""
    def __init__(self,learner,bus,mode="audit"):
        if mode not in ("audit","send","aligned"):
            raise ValueError("Unknown readout")
        self.learner,self.bus,self.mode = learner,bus,mode
        self.original = learner.model.command
        self.rows = []
        learner.model.command = self.command

    def command(self,goal,velocity,remaining):
        prior_plus_update = self.original(goal,velocity,remaining)
        if self.learner.start is None:
            return prior_plus_update
        internal,measured = correction(self.learner,goal,velocity,remaining)
        send = self.bus.tick%2==0
        self.rows.append((send,internal,measured))
        if self.mode=="audit":
            return prior_plus_update
        # Separate the update to the 30 Hz target from the two private
        # 60 Hz integration steps. Preserve CL694's table contribution.
        if not send:
            return prior_plus_update-internal
        if self.mode=="send":
            return prior_plus_update
        return prior_plus_update-internal+measured

    def summary(self):
        scale = self.learner.stride/UNIT
        result = {}
        for send,name in ((False,"internal"),(True,"send")):
            rows = [(a,b) for phase,a,b in self.rows if phase==send]
            if not rows:
                result[name] = dict(calls=0)
                continue
            x,y = np.asarray(rows).transpose(1,0,2)*scale
            delta = np.abs(x-y).max(axis=1)
            result[name] = dict(calls=len(x),nonzero=int(np.any(x!=0,axis=1).sum()),
                                half_tick=int((delta>=.5).sum()),
                                difference_ticks_p50_p95_max=np.percentile(delta,[50,95,100]).round(4).tolist())
        return result
