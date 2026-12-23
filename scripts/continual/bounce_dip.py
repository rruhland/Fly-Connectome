"""Offline release candidates from paired displacements after a quiet hold."""
from collections import deque
from statistics import median

from .bounce_onset import Pause


class Dip(Pause):
    def __init__(self,blade,timing,mode="both"):
        super().__init__(blade,firm=True)
        self.timing = timing
        self.mode = mode
        self.recent = deque(maxlen=12)
        self.pending = None

    def observe(self,t,mark,wrist,blade):
        if self.released:
            return super().observe(t,mark,wrist,blade)
        stamp = self.timing[-1][0] if self.timing and self.timing[-1] is not None else None
        rest = self.rest
        pending,self.pending = self.pending,None
        result = super().observe(t,mark,wrist,blade)
        if (rest is not None and self.rest is not None and not self.released and
                blade is not None and wrist is not None and stamp is not None):
            if mark is None and pending is not None and self.mode!="early":
                when,prior,dy,held = pending
                _,_,_,r,by,(x,y,a) = held
                dt = stamp-when
                dw = (wrist[1]-y)/a
                if (.015<dt<.078 and t-when<.10 and -.025<stamp-t<.045 and
                        abs(blade[1]-by)<.16*r and abs(wrist[0]-x)<.36*a
                        and .80<wrist[2]/a<1.45 and .42<dw<2.1
                        and dw-prior>max(.26,5.8*dt) and dw>1.35*dy
                        and (dw>.75 or wrist[2]>1.08*a)):
                    self.released = True
                    self.cue = "gap"
                    self.rest = held
                    return None
            if mark is not None and self.previous is not None and self.previous[0]==t:
                if self.consider(t,stamp,mark,wrist,blade,rest):
                    self.released = True
                    self.cue = "dip"
                    self.rest = rest
                    return float((self.blade[1]-mark[1])*.020/self.radius-.026)
        if wrist is not None and stamp is not None and blade is not None and mark is not None:
            self.recent.append((t,stamp,mark,wrist,blade))
        return result

    def consider(self,t,stamp,mark,wrist,blade,rest):
        _,u,v,r,by,(x,y,a) = rest
        dy = (mark[1]-v)/r
        dw = (wrist[1]-y)/a
        shift = (blade[1]-by)/r
        if not (.20<dy<1.5 and .08<dw<2. and abs(shift)<.16 and dy-shift>.18
                and abs(t-stamp)<.032 and abs(u-mark[0])<.39*r and abs(x-wrist[0])<.39*a
                and .75<mark[2]/r<1.35 and .75<wrist[2]/a<1.35 and self.blade[1]-mark[1]>2.5*r):
            return False
        recent = [p for p in self.recent if t-p[0]<.26]
        if (len(recent)<3 or len({p[1] for p in recent})<3 or t-recent[0][0]<.14):
            return False
        last,before,m,w,_ = recent[-1]
        dt,ds = t-last,stamp-before
        if not (.016<dt<.075 and .016<ds<.08 and t-rest[0]<.08):
            return False
        if (max(abs(p[2][1]-v) for p in recent)>.16*r or max(abs(p[3][1]-y) for p in recent)>.16*a
                or max(abs(p[4][1]-by) for p in recent)>.15*r):
            return False
        ht = (mark[1]-m[1])/r
        hw = (wrist[1]-w[1])/a
        if ht>.19 and hw>.08:
            self.pending = stamp,dw,dy,rest
        if self.mode=="gap":
            return False
        # A small, simultaneous movement is useful only above hold jitter.
        noise = median(abs(p[2][1]-v)/r+abs(p[3][1]-y)/a for p in recent)
        return (dy+dw>max(.55,6*noise) and dw>.21 and ht>.20 and hw>.16 and
                min(ht,dy)/dt+min(hw,dw)/ds>15.5)
