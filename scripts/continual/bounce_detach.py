"""Check one further exposure for a falling ball separating from a moving hand."""
from .bounce_carry import Carry, context, evidence, replay_events


def separate(row):
    """Require strong support for the fingers staying behind the moving ball."""
    return (row["contrast"]>=6. and row["fixed"]>=.88 and
            row["fixed"]-row["moving"]>=.16)


def descent(t,mark,wrist,blade,reference,rest,previous):
    """Require another rapid displacement and a corresponding wrist sighting."""
    if mark is None or blade is None or wrist is None:
        return False
    when,x,y,r,by,(u,v,a) = rest
    stamp,(px,py,_) = previous
    dt = t-stamp
    if not .015<dt<.080 or t-when>.20:
        return False
    step = (mark[1]-py)/r
    return (abs(mark[0]-x)<.6*r and abs(mark[0]-px)<.5*r and .64<mark[2]/r<1.5
            and (blade[0]-reference[0])**2+(blade[1]-reference[1])**2<(.36*reference[2])**2
            and abs(blade[1]-by)<.26*r and reference[1]-mark[1]>2.2*r
            and .6<step<3.5 and .60<.020*step/dt<2.8 and (mark[1]-y)/r>1.1
            and abs(wrist[0]-u)<.75*a and .62<wrist[2]/a<1.5 and (wrist[1]-v)/a>.50)


class Detach(Carry):
    """On ambiguous hand motion use only the next distinct table exposure."""
    def __init__(self,blade,*,timing=None,replay=None,checks=None):
        super().__init__(blade,replay=replay)
        if (replay is None)!=(checks is None):
            raise ValueError("Expected both context histories")
        self.recorded = None if checks is None else replay_events(checks)
        self.pending = None
        self.checks = []
        self.timing = timing
        self.rejected = None

    @staticmethod
    def challenge(row):
        return (row["contrast"]>=2.5 and row["moving"]>=.80 and
                row["moving"]-row["fixed"]>=.035)

    def verify(self):
        super().verify()
        if self.recorded is not None and self.checks!=list(self.recorded.values()):
            raise ValueError("Unmatched separation observations")

    def observe(self,t,mark,wrist,blade):
        frame = self.frame
        # The paired generator supplies synchronous exposures. Real and
        # replay streams must have an independently dated wrist observation.
        wt = t if self.timing is None else (
            self.timing[-1][0] if self.timing and self.timing[-1] is not None else None)
        if self.pending is not None:
            previous,patch,last = self.pending
            self.pending = self.frame = None
            if (wt is not None and wt>(previous[0] if last is None else last) and abs(wt-t)<=.05
                    and descent(t,mark,wrist,blade,self.blade,self.rest,previous)):
                row = None
                if self.recorded is not None:
                    row = self.recorded.get(t)
                    if row is not None:
                        stamp,(_,y,r) = previous
                        if row["source"]!=stamp or abs((mark[1]-y)/r-row["down"])>.000051:
                            raise ValueError("Separation does not match the preceding mark")
                elif frame is not None and frame[0]==t:
                    row = evidence((*previous,patch),frame,mark)
                if row is not None:
                    self.checks.append(row)
                    if separate(row):
                        self.released = True
                        self.cue = "separated"
                        self.previous = (t,*mark[:2])
                        return float((self.blade[1]-mark[1])*.020/self.radius-.026)
            self.rest = self.radius = None
            self.rejected = t
            return None
        rest,radius = self.rest,self.radius
        count = len(self.events)
        height = super().observe(t,mark,wrist,blade)
        if len(self.events)>count and self.challenge(self.events[-1]):
            self.rest,self.radius = rest,radius
            pos = (mark[0],mark[1],rest[3])
            patch = context(frame[1],frame[2],*pos) if frame is not None else None
            self.pending = (t,pos),patch,wt
        return height
