"""Rebound phases from registered table marks and independently dated wrist marks."""
from math import isfinite


def wrist_rate(before,after):
    """Upward image velocity in apparent ball radii/s. A reused exposure is silent."""
    if before is None or after is None:
        return None
    a,p = before
    b,q = after
    if (.015<=b-a<=.11 and abs(q[0]-p[0])<max(p[2],q[2])
            and .50<p[2]/q[2]<2.):
        return (p[1]-q[1])/(max(p[2],q[2])*(b-a))
    return None


class Rebound8:
    """Observe a fall, separation from the moving face, slowdown and return.

    A slowdown while still rising permits braking. Only a measured descent
    authorizes 'return'. No impact forecast, extrapolated point or timer
    advances the phase. Process each exposure once after release.
    """
    def __init__(self):
        self.events = []
        self.clear()

    def clear(self):
        self.last = self.face = self.wrist = self.previous = None
        self.state = self.wrist_speed = None
        self.speed = 0.
        self.approach = False

    def phase(self,now):
        if self.last is not None and 0<=now-self.last<=.065:
            return self.state
        return None

    def observe(self,t,marks,radius,width,point,timing):
        if self.last is not None and not .015<=t-self.last<=.085:
            self.clear()
        blank = self.previous is not None and self.previous[0]!=self.last
        self.last = t
        face,ball,wrist = marks
        if face is not None:
            self.face = t,face
        seen = None
        if (wrist is not None and timing is not None and 9<wrist[2]<55
                and timing[0]<=timing[1] and abs(timing[0]-t)<.035):
            seen = timing[0],wrist
        rate = wrist_rate(self.wrist,seen)
        self.wrist = seen
        # One blurred low table exposure can hide the trough. Keep the
        # observed approach, but give no instruction during the blank.
        if (ball is None and seen is not None and self.approach
                and not blank and self.state is None):
            return
        if (ball is None or point is None or not isfinite(point[2]) or radius is None
                or not .65*radius<ball[2]<1.45*radius or self.face is None
                or t-self.face[0]>.085 or (face is None and rate is None)):
            self.clear()
            return
        x,y,_ = ball
        u,v = self.face[1]
        gap = (v-y)/radius
        if not (abs(x-u)<.76*width and .4<gap<22.):
            self.clear()
            return
        previous = self.previous
        self.previous = t,x,y,gap
        if previous is None:
            return
        stamp,old_x,old_y,old_gap = previous
        dt = t-stamp
        rise = (old_y-y)/radius
        separation = gap-old_gap
        if (abs(x-old_x)>1.65*radius or abs(rise)>175.*dt or
                (abs(x-u)>.60*width and (x-u)*(x-old_x)>0)):
            self.clear()
            return
        # At normal desk rates an ordinary separation must be present in
        # the table image too. Across a single missing trough require a
        # sharp independent wrist rise and a ball clear of the current face.
        outgoing = (not blank and old_gap<3.8 and rise>.40 and separation>.35
                    and (face is not None or (rate is not None and rate>10.)))
        bridged = (blank and dt<=.15 and old_gap<6.5 and rise>-.35 and gap>3.
                   and rate is not None and (rate>16. or (rise>1. and rate>10.)))
        state = self.state
        # A closing separation confirmed by both independent views can
        # establish a downward turn before a large table displacement.
        down = rise<-.26 or (rise<-.12 and rate is not None and rate<-10.)
        if self.approach and gap>2.2 and (outgoing or bridged):
            state = "rise"
            self.approach = False
        elif down and separation<-.16:
            self.approach = True
            if state in ("rise","apex"):
                state = "return"
        elif state=="rise":
            # Near the apex the latest upward speed is small and has
            # dropped sharply. The wrist sees separation from the moving
            # paddle sooner than the table can see a downward flight.
            table_slow = self.speed>10. and rise/dt<min(11.,.46*self.speed)
            wrist_slow = (rate is not None and self.wrist_speed is not None and
                          self.wrist_speed>15. and rate<min(14.,.45*self.wrist_speed))
            if gap>2.2 and (table_slow or wrist_slow):
                state = "apex"
        else:
            self.approach = False
        if (gap<1.9 or (state=="return" and not down)
                or (self.state=="apex" and state=="apex" and rise<=.1)):
            state = None
        if state is not None and state!=self.state:
            self.events.append([t,state])
        self.state = state
        self.speed,self.wrist_speed = rise/dt,rate
