"""Compare the moving lower boundaries of two held-ball images offline."""
import numpy as np

from .bounce_carry import evidence
from .bounce_edge import Edge, edge
from .bounce_scene import IDENTITY
from .bounce_smear import Smear, change, fingers, patch


def sweep(table,wrist,skew,period):
    """Require broadening with downward motion in independently timed views.

    Express displacement and transition width in held radii. The outside
    part of an edge can move before the blurred center leaves its hold.
    A later exposure can show a larger displacement than an earlier one.
    """
    if table is None or wrist is None or not abs(skew)<=.050 or not .015<period<.10:
        return False
    t,dt = table
    w,dw = wrist
    if not (.075<t<1.25 and .055<w<1.4 and .04<dt<1.15 and .04<dw<1.15):
        return False
    # Reject a large displacement reversal and require visible motion
    # on the leading side, especially on the less advanced exposure.
    earlier,later = (t,w) if skew>=0 else (w,t)
    if later+.19<earlier or later-earlier>.38+22.*abs(skew):
        return False
    front = np.array([t+.5*dt,w+.5*dw])
    return bool(front.min()>.18 and front.max()>.33 and dt+dw>.24
                and .020*front.max()/period>.12)


class Boundary(Smear):
    """Test the preceding hold before letting a tiny descent refresh it."""
    def __init__(self,blade,timing,rule="paired"):
        super().__init__(blade,timing,rule="screen")
        if rule not in ("paired","separate","loose","guarded"):
            raise ValueError("Unknown boundary mode")
        self.variant = rule
        self.wrist_color = self.baseline = None

    def observe(self,t,mark,wrist,blade):
        frame,color,other = self.frame,self.color,self.wrist_color
        self.wrist_color = None
        rest,hold,blocked = self.rest,self.held,self.pending is not None
        if self.variant=="guarded":
            value = super().observe(t,mark,wrist,blade)
        else:
            value = Edge.observe(self,t,mark,wrist,blade)
        if self.released or blocked or self.pending is not None or self.rest is None:
            self.baseline = None
            return value
        stamp = self.timing[-1] if self.timing else None
        if (frame is None or frame[0]!=t or stamp is None or other is None
                or wrist is None or blade is None or self.radius is None
                or (self.skipped and self.skipped[-1]==t)):
            return value
        if (rest is not None and self.baseline is not None and rest[0]==self.baseline[0]
                and .015<stamp[0]-self.baseline[1]<.125 and .015<t-rest[0]<.10):
            when,x,y,r,by,(u,v,a) = rest
            if (mark is not None and abs(mark[0]-x)<.42*r and abs(blade[1]-by)<.20*r
                    and .70*r<mark[2]<1.4*r and abs(wrist[0]-u)<.50*a and .70*a<wrist[2]<1.4*a
                    and self.blade[1]-mark[1]>3*r):
                table = change(self.baseline[2],edge(color,frame[2],x,y,r))
                arm = change(self.baseline[3],edge(other,IDENTITY,u,v,a))
                if (sweep(table,arm,stamp[0]-t,t-when)
                        and abs(table[0]-(mark[1]-y)/r)<.24 and abs(arm[0]-(wrist[1]-v)/a)<.28
                        and table[0]-(blade[1]-by)/r>.075):
                    support = fingers(self.baseline[4],patch(frame,x,y,r),table[0])
                    check = evidence(hold,frame,mark) if hold is not None else None
                    if ((check is None or not self.challenge(check))
                            and (support=="separate" or self.variant in ("paired","loose") and support!="attached")
                            and (self.variant=="loose" or max(table[1],arm[1])>.21)):
                        self.rest = rest
                        self.released,self.cue = True,"boundary"
                        return float((self.blade[1]-mark[1])*.020/self.radius-.026)
        if self.rest[0]==t:
            _,x,y,r,_,(u,v,a) = self.rest
            self.baseline = (t,stamp[0],edge(color,frame[2],x,y,r),edge(other,IDENTITY,u,v,a),
                             patch(frame,x,y,r))
        return value
