"""Offline release experiment for short losses after a stationary two-view hold."""
from collections import deque

from .bounce_edge import Edge


class Rejoin(Edge):
    """Supplement the ordinary release only after losing a table observation."""

    def __init__(self,blade,timing,rule="both",**kwargs):
        super().__init__(blade,timing=timing,**kwargs)
        if rule not in ("both","paired","wrist"):
            raise ValueError("Unknown recovery cue")
        self.rule = rule
        self.sights = deque(maxlen=10)
        self.gap = None

    def observe(self,t,mark,wrist,blade):
        stamp = self.timing[-1][0] if self.timing and self.timing[-1] is not None else None
        pending = self.pending is not None
        height = super().observe(t,mark,wrist,blade)
        if self.released:
            return height
        if (pending or self.pending is not None or self.rest is None or self.radius is None
                or blade is None or (self.skipped and self.skipped[-1]==t)):
            self.sights.clear()
            self.gap = None
            return height
        when,u,v,r,by,(x,y,a) = self.rest
        if t==when:
            self.gap = None
        if mark is None:
            self.gap = t
        if (stamp is None or wrist is None or abs(stamp-t)>.060
                or abs(wrist[0]-x)>.73*a or not .64*a<wrist[2]<1.5*a):
            return height
        if self.sights and self.sights[-1][0]>=stamp:
            return height
        previous = self.sights[-1] if self.sights else None
        self.sights.append((stamp,wrist[1]))
        if (previous is None or self.gap is None or not when<self.gap<=t
                or not .030<t-when<.205 or abs(blade[1]-by)>.25*r):
            return height
        dt = stamp-previous[0]
        down = (wrist[1]-y)/a
        step = (wrist[1]-previous[1])/a
        if not (.015<dt<.183 and .86<down<6. and .55<step<6. and
                .255<step*.020/dt<2.65):
            return height
        if mark is not None and self.rule!="wrist":
            # Same measured ball on both views after a gap. Allow for
            # perspective and clock skew in the apparent fall distances.
            drop = (mark[1]-v)/r
            if (self.previous is not None and self.previous[0]==t
                    and abs(mark[0]-u)<.35*r+.16*(mark[1]-v)
                    and .59*r<mark[2]<1.48*r and self.blade[1]-mark[1]>2.2*r
                    and 1.55<drop<6.5 and .020*drop/(t-when)>.37
                    and .38*drop<down<1.9*drop and drop+down>4.6):
                self.released = True
                self.cue = "rejoin"
                return float((self.blade[1]-mark[1])*.020/self.radius-.026)
        if mark is None and self.rule!="paired":
            # Two distinct moving wrist sightings after a quiet interval.
            # The blank table mark stays blank. Relay may use the wrist at
            # its original timestamp, never as a measured table position.
            prior = (previous[1]-y)/a
            if (dt<.082 and .30<prior<down and down>1.85 and step*.020/dt>.55
                    and .025<stamp-when<.195 and self.blade[1]-v>(1.35*down+2.)*r):
                self.released = True
                self.cue = "wrist_gap"
                return None
        return height
