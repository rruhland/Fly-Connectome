"""Recover a paired descent from a measured hold using both camera clocks."""
from .bounce_onset import Pause


class Departure(Pause):
    def __init__(self,blade,timing,*,mode="both"):
        super().__init__(blade,firm=True)
        if mode not in ("both","absent","skew","lag","distinct","guard","clean"):
            raise ValueError("Unknown departure condition")
        self.timing = timing
        self.mode = mode
        self.face = None
        self.wrist = None

    def changed(self,rest,mark):
        if (self.wrist is None or mark is None or not self.timing or self.timing[-1] is None):
            return False
        before,last = self.wrist
        dt = self.timing[-1][0]-before
        x,y,r = rest[5]
        return (.015<dt<.107 and abs(last[0]-x)<.4*r and abs(last[1]-y)<.125*r
                and .72*r<last[2]<1.35*r and (mark[1]-last[1])/r>max(.17,4.8*dt))

    def departure(self,t,prev,mark,wrist,blade):
        cue = super().departure(t,prev,mark,wrist,blade)
        if cue=="paired" and self.mode in ("guard","clean"):
            if not self.changed(self.rest,wrist):
                return None
        return cue

    def observe(self,t,mark,wrist,blade):
        if self.released:
            return super().observe(t,mark,wrist,blade)
        old = self.previous
        rest = self.rest
        value = super().observe(t,mark,wrist,blade)
        distinct = rest is not None and self.changed(rest,wrist)
        if wrist is not None and self.timing and self.timing[-1] is not None:
            self.wrist = self.timing[-1][0],wrist
        if (self.released or rest is None or self.rest is None or old is None or mark is None or
                self.previous is None or self.previous[0]!=t or wrist is None or
                not self.timing or self.timing[-1] is None):
            if blade is not None:
                self.face = t,blade
            return value
        face = self.face
        if blade is not None:
            self.face = t,blade
        if self.mode=="guard" or (self.mode in ("distinct","clean") and not distinct):
            return value
        cue = self.paired_step(t,old,mark,wrist,blade,rest,face,self.timing[-1][0])
        if cue:
            self.cue = cue
            self.released = True
            self.rest = rest
            return float((self.blade[1]-mark[1])*.020/self.radius-.026)
        return value

    def paired_step(self,t,old,mark,wrist,blade,rest,face,stamp):
        when,x,y,r,by,(u,v,a) = rest
        dt = t-old[0]
        if (not .015<dt<.12 or not 0<t-when<.15 or not when<stamp
                or not -.038<stamp-t<.045 or abs(mark[0]-x)>.47*r or
                abs(wrist[0]-u)>.5*a or not .71<mark[2]/r<1.42 or
                not .7<wrist[2]/a<1.42 or self.blade[1]-mark[1]<2.4*r):
            return None
        y1 = (mark[1]-y)/r
        y2 = (wrist[1]-v)/a
        rate = .020*min(y1/(t-when),(mark[1]-old[2])/(r*dt))
        if blade is None:
            if self.mode=="lag" or face is None or t-face[0]>.115:
                return None
            last = face[1]
            if (abs(last[1]-by)<.17*r and abs(last[0]-self.blade[0])<.3*r
                    and .62<y1<4. and .34<y2<4. and rate>.225):
                return "recent_face"
        elif self.mode!="absent":
            shift = (blade[1]-by)/r
            if abs(shift)>.18 or y1-shift<.23 or abs(old[2]-y)>.16*r:
                return None
            if self.mode in ("skew","lag","distinct","clean"):
                # Allow a smaller wrist change only if that exposure actually
                # precedes the table frame and the held reference was recent.
                if (not .003<t-stamp<.026 or t-when>.075 or abs(old[2]-y)>.115*r or
                        not .44<y1<1.2 or not .20<y2<.55 or rate<.21):
                    return None
                elapsed = (.040*y1/9.81)**.5
                expected = y1*(1.-(t-stamp)/elapsed)**2
                if .45*expected<=y2<=1.35*expected:
                    return "skew"
                return None
            if (.30<y1<1.5 and .16<y2<2. and rate>.195
                    and .020*y2/(stamp-when)>.115):
                return "paired_rate"
        return None
