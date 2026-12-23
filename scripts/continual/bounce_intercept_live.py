"""Causal first-descent timing and idle encoder scheduling for desk drops."""
from math import isfinite, sqrt
from statistics import median

import numpy as np

from .bounce_arrival import arrival
from .bounce_pitch import PITCH


def intercept_interval(now,history,wrist=None):
    """Seconds to the next *idle* read, never a deadline or a release cue.

    Preserve the native camera scheduler. Monitor deliveries include JPEG
    work and can be phase shifted by most of a table exposure. Estimate the
    relative phase of completed wrist images on the local monotonic clock.
    """
    if len(history)<5 or not isfinite(now):
        return None
    rows = history[-9:]
    if rows[-1][2]:
        return arrival(now,history)
    if any(native or not 0<=end-stamp<=.040 or end>now for stamp,end,native in rows):
        return None
    if now-rows[-1][1]>.064 or any(b[1]<=a[1] for a,b in zip(rows,rows[1:])):
        return None
    gaps = [b[0]-a[0] for a,b in zip(rows,rows[1:])]
    period = median(gaps)
    if not (.028<period<.056 and min(gaps)>=.015 and max(gaps)<=.090):
        return None
    if 3*sum(abs(g-period)<=.0015 for g in gaps)<2*len(gaps):
        return None
    margin = .006
    if wrist is not None and len(wrist)==len(history):
        phase = [(wt[1]-row[1]+.5*period)%period-.5*period
                 for row,wt in zip(rows[-5:],wrist[-5:])
                 if wt is not None and 0<=wt[1]-wt[0]<=.040 and wt[1]<=now]
        if len(phase)>=3:
            # Bias toward waiting for the second view. Do not pause a
            # control cycle or wait for a fresh frame inside the motor loop.
            margin += min(period/4,max(0.,sorted(phase)[2*len(phase)//3]))
    processing = median(end-stamp for stamp,end,_ in rows)
    due = rows[-1][0]+period+processing+margin-now
    if due>.042:
        due -= .032
    return min(.042,max(.022,due))


def forecast(samples,center,active):
    """Return (held height, frame period, apparent crossing stamp) or None.

    The ball starts at rest. Use only public points available at release.
    Apparent time is in the table image clock, before delivery correction.
    """
    recent = []
    for s in reversed(samples):
        if s["sampled"]>active:
            continue
        if s["stamp"]<active-.34:
            break
        if not s["stamp"]<=s["sampled"]<=active:
            return None
        recent.append(s)
    recent.reverse()
    if len(recent)<4 or recent[-1]["point"] is None or active-recent[-1]["stamp"]>.09:
        return None
    gaps = [b["stamp"]-a["stamp"] for a,b in zip(recent,recent[1:])]
    period = median(gaps)
    if min(gaps)<=0. or not .016<=period<=.065:
        return None
    heights = [s["point"][2]-center[2] for s in recent[:-1] if s["point"] is not None]
    if len(heights)<3 or not all(map(isfinite,heights)):
        return None
    rest = median(heights)
    z = recent[-1]["point"][2]-center[2]
    if not (.005<z<rest-.003 and rest<.45 and median(abs(h-rest) for h in heights)<.008):
        return None
    return rest,period,recent[-1]["stamp"]+_remaining(rest,z)


def _remaining(rest,z):
    return sqrt(2*rest/9.81)-sqrt(2*(rest-z)/9.81)


class Intercept:
    """Protect an already issued lift when a fresh falling mark confirms it.

    Never initiate a stroke, add an upward command or invent a camera mark.
    Only trim an early downward correction on an already raised reference.
    """
    def __init__(self):
        self.prediction = None
        self.last = None
        self.adjustments = []
        self.start_ms = self.refined_ms = None

    def report(self):
        return dict(arrival_ms=self.start_ms,refined_ms=self.refined_ms,
                    protected_ms=list(self.adjustments))

    def shape(self,action,offset,stride,vertical,samples,center,active,now,opening_used):
        if active is None or not 0<=now-active<=.100 or not samples:
            return action
        if self.last is None:
            self.prediction = forecast(samples,center,active)
            if self.prediction is not None:
                _,period,stamp = self.prediction
                self.start_ms = round(1000*(stamp-active-1.25*period))
            self.last = samples[-1]
            return action
        if self.prediction is None or not opening_used:
            return action
        sample = samples[-1]
        if not (self.last["stamp"]<sample["stamp"]<=sample["sampled"]<=now):
            return action
        previous,self.last = self.last,sample
        rest,period,stamp = self.prediction
        if (sample["point"] is None or previous["point"] is None or now-sample["stamp"]>.075
                or not .015<=sample["stamp"]-previous["stamp"]<=.105):
            return action
        z = sample["point"][2]-center[2]
        if not .015<z<min(rest-.005,previous["point"][2]-center[2]-.005):
            self.prediction = None
            return action
        refined = sample["stamp"]+_remaining(rest,z)
        if abs(refined-stamp)>.030:
            self.prediction = None
            return action
        # Desk 29's camera delay estimate is approximate. Never extend
        # protection past the midpoint forecast or beyond the first 100 ms.
        self.refined_ms = round(1000*(refined-active-1.25*period))
        if now>=.5*(refined+stamp)-1.25*period:
            return action
        use = (vertical<0.) & (offset[PITCH]<0.) & (action[PITCH]>0.)
        if not use.any():
            return action
        out = action.copy()
        # Keep any part that would pass the home reference. Do not suppress
        # a commanded backswing beyond the raised side of the target.
        protected = np.minimum(-offset[PITCH]/stride[PITCH],action[PITCH])
        out[PITCH] = np.where(use,action[PITCH]-protected,action[PITCH])
        self.adjustments.append(round(1000*(now-active)))
        return out
