"""Recover lift travel on subsequent descents using current joint feedback."""
from collections import deque

import numpy as np

from .bounce_follow import rising
from .bounce_unwind import Early, relax


def returning(samples,center,now):
    """Time to the starting plane from a descending pair after a rise."""
    rows = [s for s in samples[-5:] if s["point"] is not None]
    if len(rows)<2:
        return None
    a,b = rows[-2:]
    dt = b["stamp"]-a["stamp"]
    age = now-b["stamp"]
    z = b["point"][2]-center[2]
    dz = b["point"][2]-a["point"][2]
    if not (.015<dt<.10 and 0<=age<.09 and .004<z<.32 and dz<-.006):
        return None
    v = dz/dt-4.905*dt
    if v< -3.8:
        return None
    return (np.sqrt(v*v+19.62*z)+v)/9.81-age-1.25*min(dt,.05)


class Rebound(Early):
    """After each visible ascent, allow one return toward the starting pose.

    The original first stroke, its recovery and the adaptive pitch split
    still apply. Only a demonstrated upward response during this attempt
    can enable the additional recovery. Never assume a contact took place.
    """
    shift = 0.
    duration_s = .09

    def __init__(self,window,follow,center,clock):
        super().__init__(window,follow,center,clock,fixed=True)
        self.ready = False
        self.last = self.cross = self.start_time = None
        self.when = []
        self.history = deque(maxlen=3)
        self.peak = 0.

    def fraction(self,weight):
        return .85*float(np.clip((self.peak-.10)/.08,0.,1.))

    def observe_speed(self,now):
        # The response bank supplies measured degrees from the loaded pose
        # and the vertical Jacobian in meters per radian. Reject reversals.
        height = np.radians(self.window.measured)@self.window.vertical
        self.history.append((now,height))
        if len(self.history)==3:
            a,b,c = self.history
            if (.016<=b[0]-a[0]<=.055 and .016<=c[0]-b[0]<=.055 and a[1]<b[1]<c[1]):
                self.peak = max(self.peak,float((c[1]-a[1])/(now-a[0])))

    def __call__(self,action,offset,stride,weight):
        base = super().__call__(action,offset,stride,weight)
        now = self.clock()
        if self.start_time is None:
            self.start_time = now
        self.observe_speed(now)
        rows = self.follow.samples
        if not self.follow.seen or not rows or now-self.start_time<.10:
            return base
        if self.last!=rows[-1]["stamp"]:
            self.last = rows[-1]["stamp"]
            if rising(rows):
                self.ready = True
            elif self.ready:
                dt = returning(rows,self.center,now)
                if dt is not None and -.08<dt<.14:
                    self.cross = now+max(dt,0.)
                    self.ready = False
        if self.cross is not None and 0.<=now-self.cross-self.shift<self.duration_s:
            gain = self.fraction(weight)
            if gain:
                self.when.append(round(1000*(now-self.start_time)))
                return relax(base,offset,stride,gain)
        return base
