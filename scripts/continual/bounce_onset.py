"""Recognize descent relative to a steady ball and the registered blade."""
from collections import deque

import numpy as np

from .bounce_desk import Vertical


class Pause(Vertical):
    """Keep the desk height scale. Require a longer pause before acting.

    In Ready the wrist can corroborate descent, but cannot supply height
    or velocity. A wrist frame can be paired with two table frames.
    Only the offline bridge experiment estimates a missing table height.
    """
    def __init__(self,blade,*,paired=True,firm=False,bridge=False):
        super().__init__(blade)
        self.paired = paired
        self.firm = firm
        self.bridge = bridge
        self.samples = deque(maxlen=12)
        self.rest = self.cue = None

    def learn_pause(self,t):
        if self.anchor is None or len(self.samples)<3 or t-self.samples[0][0]<.145:
            return
        xy = np.asarray([s[1] for s in self.samples])
        u,v,a = np.median(xy,axis=0)
        quiet = (abs(xy[:,0]-u)<.36*a)&(abs(xy[:,1]-v)<.23*a)
        # Tolerate one bad sighting. Verify elapsed time over usable marks.
        if not quiet[-1] or quiet.sum()<max(3,len(xy)-1):
            return
        if t-self.samples[int(np.argmax(quiet))][0]<(.18 if self.firm else .145):
            return
        wr = [s[2] for s in self.samples if s[2] is not None and 9<s[2][2]<55]
        ys = [s[3][1] for s in self.samples if s[3] is not None]
        if ys and len(wr)>=2:
            self.rest = t,u,v,a,np.median(ys),np.median(wr,axis=0)

    def departure(self,t,prev,mark,wrist,blade):
        when,u,v,a,by,(h,b,c) = self.rest
        dt = t-prev[0]
        dy = (mark[1]-v)/a
        shift = (blade[1]-by)/a
        if not (.015<=dt<=.145 and abs(mark[0]-u)<.56*a and .65<mark[2]/a<1.5
                and abs(shift)<.26 and dy-shift>.22 and self.blade[1]-mark[1]>2.2*a):
            return None
        step = (mark[1]-prev[2])/a
        speed = .020*(mark[1]-prev[2])/a/dt
        sustained = min(speed,dy*.020/(t-when))
        if speed>=3.5:
            return None
        if dy>.70 and sustained>.23:
            return "table"
        if (self.paired and wrist is not None and .65<wrist[2]/c<1.50
                and abs(wrist[0]-h)<.6*c and (wrist[1]-b)/c>(.32 if self.firm else .19)
                and abs(prev[2]-v)<.14*a and dt<.086 and step>.31
                and dy>.30 and sustained>.195):
            return "paired"
        return None

    def missing(self,t,prev,wrist,blade):
        """Estimate a single blank table exposure during a paired descent."""
        if (self.rest is None or prev is None or wrist is None or blade is None
                or not .015<t-prev[0]<.081):
            return None
        when,u,v,a,by,(h,b,c) = self.rest
        shift = (wrist[1]-b)/c
        if (t-when<.15 and .19<(prev[2]-v)/a<.65 and abs(prev[1]-u)<.4*a
                and abs(blade[1]-by)<.2*a and .7<wrist[2]/c<1.45
                and abs(wrist[0]-h)<.46*c and .46<shift<1.65):
            self.released = True
            self.cue = "bridge"
            return float((self.blade[1]-v)*.020/self.radius-.026-shift*.020)
        return None

    def observe(self,t,mark,wrist,blade):
        if self.released:
            return super().observe(t,mark,wrist,blade)
        prev = self.previous
        # Keep the original acquisition, mark checks and jitter suppression.
        # Replace its two-frame trigger until this detector observes descent.
        height = super().observe(t,mark,wrist,blade)
        original,self.released = self.released,False
        if not self.history:
            self.samples.clear()
        if self.anchor is None or (self.rest is not None and t-self.rest[0]>.215):
            self.rest = None
        while self.samples and t-self.samples[0][0]>.30:
            self.samples.popleft()
        if mark is None and self.bridge:
            return self.missing(t,prev,wrist,blade)
        if mark is None or self.previous is None or self.previous[0]!=t:
            return height
        if self.rest is not None and prev is not None and blade is not None:
            self.cue = self.departure(t,prev,mark,wrist,blade)
            if self.cue is not None:
                self.released = True
                return float((self.blade[1]-mark[1])*.020/self.radius-.026)
        self.samples.append((t,mark,wrist,blade))
        self.learn_pause(t)
        if original:
            return float((self.blade[1]-self.anchor[2])*.020/self.radius-.026)
        return height
