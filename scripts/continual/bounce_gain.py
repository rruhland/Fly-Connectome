"""Offline experiment with pitch gain from sustained encoder travel."""
from collections import deque

import numpy as np

from .bounce_pitch import strength
from .bounce_reuse import Reuse


class Gain(Reuse):
    def __init__(self,window,follow,center,clock,rule):
        super().__init__(window,follow,center,clock)
        self.rule = rule
        self.motion = deque(maxlen=4)
        self.response = 0.
        self.changed = []

    def estimate(self,now):
        q = self.window.measured
        self.motion.append((now,q.copy()))
        if len(self.motion)<4:
            return
        t = np.array([x[0] for x in self.motion])
        if not np.all((np.diff(t)>=.016)&(np.diff(t)<=.055)):
            return
        angles = np.stack([x[1] for x in self.motion])
        delta = -np.diff(angles,axis=0)
        if np.max(abs(delta))>3.:
            return
        # Median rate rejects a single large step or an isolated spike.
        rate = np.median(delta.sum(axis=1)/np.diff(t))
        self.response = max(self.response,strength(.1*rate))

    def __call__(self,action,offset,stride,weight):
        now = self.clock()
        self.estimate(now)
        w = weight
        if self.follow.seen:
            if self.rule=="replace":
                w = self.response
            elif self.rule=="vertical":
                w = max(weight,float(np.clip((self.peak-.08)/.08,0.,1.)))
            elif self.rule=="full":
                w = 1.
            elif self.rule=="raised":
                w = max(weight,self.response)
            elif self.rule=="soft":
                w = max(weight,.5*self.response)
        if w!=weight:
            elapsed = now-self.start_time if self.start_time is not None else 0.
            self.changed.append([round(1000*elapsed),round(w,4)])
        return super().__call__(action,offset,stride,w)
