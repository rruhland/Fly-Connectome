"""Learn a local noise floor from the stationary part of each release."""
import numpy as np

from .bounce_onset import Pause


class Quiet(Pause):
    """Recognize a paired downward innovation during a confirmed steady hold."""
    def __init__(self,blade,*,adapt=True):
        super().__init__(blade,firm=True)
        self.adapt = adapt
        self.noise = None

    def learn_pause(self,t):
        super().learn_pause(t)
        if self.rest is None or self.rest[0]!=t:
            return
        _,_,y,r,_,(_,v,a) = self.rest
        table = [abs(m[1]-y)/r for _,m,_,_ in self.samples]
        wrist = [abs(w[1]-v)/a for _,_,w,_ in self.samples if w is not None]
        self.noise = None
        if len(wrist)>=3:
            self.noise = (float(np.median(table)),float(np.median(wrist)))

    def departure(self,t,prev,mark,wrist,blade):
        cue = super().departure(t,prev,mark,wrist,blade)
        if cue is not None or self.noise is None or wrist is None or not self.samples:
            return cue
        when,x,y,r,by,(u,v,a) = self.rest
        dt = t-prev[0]
        last = self.samples[-1][2]
        if (last is None or not .023<dt<.065 or t-when>.09
                or abs(mark[0]-x)>.39*r or abs(wrist[0]-u)>.43*a
                or abs(blade[1]-by)>.20*r or self.blade[1]-mark[1]<3*r
                or not .8<mark[2]/r<1.25 or not .8<wrist[2]/a<1.3):
            return None
        sy,sv = self.noise if self.adapt else (0.,0.)
        dy = (mark[1]-y)/r
        dw = (wrist[1]-v)/a
        step = (mark[1]-prev[2])/r
        jump = (wrist[1]-last[1])/a
        if (abs(prev[2]-y)<.12*r and abs(last[1]-v)<.16*a
                and max(.16,6*sy)<dy<1.15 and max(.4,6*sv)<dw<1.75
                and step>max(.16,3.5*dt) and jump>.37
                and dy-(blade[1]-by)/r>.14):
            return "quiet"
        return None
