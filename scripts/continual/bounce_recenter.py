"""Offline experiment in releasing pitch between active lifts."""
import numpy as np

from .bounce_pitch import PITCH
from .bounce_reserve import Reserve
from .bounce_ascent import Recent


def opening(window,mode):
    """Fraction of proximal lift to defer by one exchange, using previous responses."""
    rates = window.speeds[:3].mean(axis=0)
    weights = window.response_weights()
    if mode=="swap":
        weights = np.roll(weights,1,axis=1)
    if mode=="fixed":
        weights = np.full_like(weights,1./len(weights))
    if mode=="total":
        return float(np.clip(((rates*weights).sum()-.054)/.108,0.,1.))
    # Estimate the shoulder and elbow contribution independently of the wrist.
    speed = (rates*weights).sum(axis=0)[:2]
    if mode=="joint":
        return np.clip((speed-.018)/.036,0.,1.)
    return float(np.clip((speed.sum()-.036)/.072,0.,1.))


class Recenter(Reserve):
    def __init__(self,*args,mode):
        super().__init__(*args,rule="strong")
        self.strategy = mode
        self.adjustments = []
        self.deferred = None

    def __call__(self,action,offset,stride,weight):
        if self.strategy=="alone":
            out = Recent.__call__(self,action,offset,stride,weight)
        else:
            out = super().__call__(action,offset,stride,weight)
        now = self.clock()
        dt = now-self.start_time
        result = out.copy()
        if self.strategy in ("defer","fixed","swap","joint","always","uniform","retain","alone","total"):
            if self.deferred is None:
                fraction = opening(self.window,self.strategy)
                if self.strategy=="always":
                    fraction = 1.
                elif self.strategy=="uniform":
                    fraction = .5
                self.deferred = fraction*np.minimum(out[1:3],0.)
                result[1:3] -= self.deferred
            elif dt<.06 and self.strategy!="retain":
                result[1:3] += self.deferred
                self.deferred = np.zeros(2)
        elif self.strategy.startswith("lead"):
            if dt<.03:
                if self.strategy!="lead_delay":
                    result[3] *= 1.6 if result[3]<0. else 1.
                if self.strategy!="lead_wrist":
                    scale = dict(lead_half=.5,lead_adapt=1.-weight,
                                 lead_soft=1.-.5*weight).get(self.strategy,0.)
                    result[1:3] *= scale
                    if self.strategy=="lead_transfer":
                        result[2] = out[2]
        elif self.strategy.startswith("ramp"):
            if dt<.085:
                first,second = {"ramp":(.45,1.),"ramp_zero":(0.,1.),
                                "ramp_high":(.7,1.4),"ramp_hold":(.65,.65),
                                "ramp_low":(.3,.6),"ramp_delay":(0.,1.75)}[self.strategy]
                cap = first if dt<.030 else second if dt<.06 else second+.6
                result[PITCH] = np.maximum(out[PITCH],(-np.deg2rad(cap)-offset[PITCH])/stride[PITCH])
        elif self.strategy in ("roll","pan","both"):
            for i,name in ((4,"roll"),(0,"pan")):
                if self.strategy in (name,"both"):
                    result[i] = 0.
        elif (.085<=dt<.185 and self.peak>=.12 and self.until is None):
            # Shift the reset, not the upward command. The outer desk limiter
            # restricts backswing to demonstrated travel on each joint.
            amount = {"full":1.5,"small":.3,"relative":.75,"reset_only":0.}[self.strategy]
            delta = (np.deg2rad(amount)-offset[PITCH])/stride[PITCH]
            result[PITCH] = np.maximum(out[PITCH],delta)
        if np.any(result!=out):
            self.adjustments.append(round(1000*dt))
        return result
