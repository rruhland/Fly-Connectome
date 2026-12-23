"""Estimate a short return during the first observed ascent."""
import math
from statistics import median

import numpy as np

from .bounce_ascent import Recent
from .bounce_pitch import PITCH


def flight(samples,center,start,now):
    """Estimate arrival and apex relative to home. Time units are seconds."""
    rows = [(s["stamp"],s["point"][2]-center[2]) for s in samples[-12:]
            if s["point"] is not None and start<=s["stamp"]<=now]
    if len(rows)<2 or now-rows[-1][0]>.080:
        return None
    i = min(range(len(rows)),key=lambda j:rows[j][1])
    t,z = rows[-1]
    if not (-.035<rows[i][1]<.085 and .010<z<.22 and
            max(h for _,h in rows[i:])-rows[i][1]>.012 and i<len(rows)-1):
        return None
    run = rows[max(i,len(rows)-4):]
    if len(run)>2 and run[0]==rows[i]:
        run = run[1:]
    rates = []
    for (ta,a),(tb,b) in zip(run,run[1:]):
        dt = tb-ta
        if not .015<dt<.103:
            return None
        rates.append((b-a)/dt-9.81*(t-(ta+tb)/2))
    v = median(rates)
    if not -2.2<v<2.2:
        return None
    recent = samples[-6:]
    period = median(b["stamp"]-a["stamp"] for a,b in zip(recent,recent[1:]))
    apex = z+v*v/19.62
    wait = (math.sqrt(19.62*apex)+v)/9.81-(now-t)-1.25*min(.05,period)
    return wait,apex


def demand(samples,center,start,apex):
    """Additional surface speed under the observed first height retention.

    Approximate the next flight using a vertical, stationary first impact.
    This folds any prior assistance into the apparent speed ratio.
    """
    held = [s["point"][2]-center[2] for s in samples
            if s["point"] is not None and .045<=start-s["stamp"]<=.32]
    if len(held)<3:
        return None
    height = median(held)
    if not .10<height<.40 or not 0.<apex<height:
        return None
    retention = math.sqrt(apex/height)
    return max(0.,(math.sqrt(19.62*.045)-retention*math.sqrt(19.62*apex))/(1.+retention))


class Reserve(Recent):
    def __init__(self,*args,rule):
        super().__init__(*args)
        self.rule = rule
        self.until = None
        self.strength_scale = 1.
        self.boost = []

    def __call__(self,action,offset,stride,weight):
        base = super().__call__(action,offset,stride,weight)
        now = self.clock()
        if not .13<now-self.start_time<.46 or self.peak<.12:
            return base
        if self.until is None:
            estimate = flight(self.follow.samples,self.center,self.start_time,now)
            if estimate is None:
                return base
            wait,apex = estimate
            lead = dict(early=.16,late=.08).get(self.rule,.12)
            if not .005<wait<=lead or apex>.14:
                return base
            if self.rule in ("scaled","loss"):
                target = demand(self.follow.samples,self.center,self.start_time,apex)
                if not target:
                    return base
                if self.rule=="scaled":
                    self.strength_scale = min(1.,target/self.peak)
            self.until = now+wait
        if now>=self.until:
            return base
        strength = dict(light=.5,strong=2.,scaled=2.,loss=2.).get(self.rule,1.)
        out = base.copy()
        step = np.where(self.lift<0.,np.minimum(strength*self.lift-base[PITCH],0.),0.)
        if step.any():
            self.boost.append(round(1000*(now-self.start_time)))
            out[PITCH] += self.strength_scale*step
        return out
