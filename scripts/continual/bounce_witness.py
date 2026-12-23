"""Late wrist evidence for a partial descent in the table view."""
from .bounce_onset import Pause


class Witness(Pause):
    """Keep the two real clocks. Only a held reference can arm this cue."""
    def __init__(self,blade,*,mode="pair"):
        super().__init__(blade,firm=True)
        self.mode = mode
        self.partial = None
        self.latest = None

    def observe(self,t,mark,wrist,blade):
        if self.released:
            return super().observe(t,mark,wrist,blade)
        if mark is not None:
            self.partial = None
        self.latest = t
        return super().observe(t,mark,wrist,blade)

    def departure(self,t,prev,mark,wrist,blade):
        cue = super().departure(t,prev,mark,wrist,blade)
        if cue is not None:
            return cue
        when,u,v,a,by,_ = self.rest
        dt = t-prev[0]
        dy = (mark[1]-v)/a
        step = (mark[1]-prev[2])/a
        shift = (blade[1]-by)/a
        if (.015<=dt<=.105 and t-when<=.125 and abs(prev[2]-v)<.19*a
                and abs(mark[0]-u)<.53*a and .67<mark[2]/a<1.4
                and abs(shift)<.23 and dy-shift>.10 and self.blade[1]-mark[1]>2.5*a
                and .12<dy<2.5 and step>.10):
            self.partial = t,dy,step,dt,self.rest,mark[1]
        return None

    def confirm(self,stamp,wrist):
        if self.released or self.partial is None or wrist is None or self.rest is None:
            return None
        t,dy,step,dt,rest,y = self.partial
        when,_,_,_,_,(x,v,a) = rest
        if (not -.04<=stamp-t<=.075 or stamp<=when or self.latest-t>.08
                or abs(wrist[0]-x)>.54*a or not .68<wrist[2]/a<1.45):
            return None
        dw = (wrist[1]-v)/a
        speed = min(step/dt,dy/(t-when))*.020
        if not .12<dw<3.2:
            return None
        if self.mode=="firm":
            accepted = speed>.18 and dy>.30 and dw>.32
        elif self.mode=="pair":
            accepted = speed>.12 and dy>.19 and dw>.30 and dy+dw>.72
        elif self.mode=="fast":
            accepted = speed>.09 and dy>.15 and dw>.20 and dy+dw>.54
        elif self.mode=="lead":
            accepted = speed>.08 and dy>.15 and dw>.48 and .02*dw/(stamp-when)>.15
        else:
            raise ValueError("Unknown witness")
        if not accepted:
            return None
        self.released = True
        self.cue = "witness"
        return t,float((self.blade[1]-y)*.020/self.radius-.026)
