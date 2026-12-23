"""A feedback-only desk adapter for CL694. No simulated ball samples."""
import numpy as np

from .bounce_grip import Grip, evidence, motion
from .bounce_smear import fingers, patch
from .bounce_leverage import Allocation
from .bounce_pitch import PITCH
from .bounce_relay import Relay


class GapGrip(Grip):
    """Accept a short table blank only with an accelerating measured wrist fall.

    Keep Grip in charge of ordinary release and its hand rejection. The
    first motion must be seen in both views after a locked pause. The
    second wrist sighting must be distinct, aligned and still over center.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.pair = None

    def observe(self,t,mark,wrist,blade):
        prior,self.pair = self.pair,None
        rest = self.rest
        result = super().observe(t,mark,wrist,blade)
        if (self.released or self.pending is not None or self.rest is None or
                rest is None or wrist is None or blade is None or not self.timing or
                self.timing[-1] is None or self.rejected==t):
            return result
        wt = self.timing[-1][0]
        when,x,y,r,by,(u,v,a) = rest
        if (abs(wt-t)>.032 or abs(wrist[0]-u)>.42*a or not .66*a<wrist[2]<1.45*a
                or abs(blade[1]-by)>.17*r or abs(blade[0]-self.blade[0])>.25*self.blade[2]):
            return result
        dw = (wrist[1]-v)/a
        if mark is not None:
            dy = (mark[1]-y)/r
            if (.015<t-when<.080 and self.rest[0]==when and .20<dy<.75 and .12<dw<.88
                    and abs(mark[0]-x)<.42*r and .72*r<mark[2]<1.4*r
                    and self.blade[1]-mark[1]>4*r):
                self.pair = when,t,wt,dy,dw
        elif prior is not None:
            start,prev,stamp,dy,first = prior
            dt = wt-stamp
            if (when==start and .015<t-prev<.080 and .015<dt<.080 and
                    .92<dw<3.6 and dw>1.7*dy and dw-first>max(.60,19.*dt)
                    and .020*(dw-first)/dt<2.35 and t-when<.155):
                self.released = True
                self.cue = "gap"
                # The missing table point remains blank. The independently
                # dated wrist observation supplies the actual height cue.
                return None
        return result


class GuardedGap(GapGrip):
    """Check attachment on the last clear image before using a wrist descent."""
    def __init__(self,*args,gaps=None,**options):
        super().__init__(*args,**options)
        if (self.saved is None)!=(gaps is None) or (gaps is not None and not isinstance(gaps,list)):
            raise ValueError("Expected complete gap observations")
        self.saved_gaps = gaps
        self.gaps = []

    def observe(self,t,mark,wrist,blade):
        prior = self.pair
        if prior is not None:
            first = prior[4]
            if (len(self.timing)<3 or self.timing[-3] is None or wrist is None or self.rest is None
                    or not .015<prior[2]-self.timing[-3][0]<.09
                    or .020*first>.14*(prior[2]-self.timing[-3][0])
                    or (wrist[1]-self.rest[5][1])/self.rest[5][2]-first<1.):
                self.pair = None
        ref,image,rest = self.grip,self.frame,self.rest
        result = super().observe(t,mark,wrist,blade)
        checking_gap = self.released and self.cue=="gap" and prior is not None
        if self.pair is not None or checking_gap:
            key = [t,rest[0],self.timing[-1][0]]
            down = (wrist[1]-rest[5][1])/rest[5][2] if checking_gap else self.pair[3]
            if self.saved_gaps is not None:
                i = len(self.gaps)
                row = self.saved_gaps[i] if i<len(self.saved_gaps) else None
                if (not isinstance(row,list) or row[:-1]!=key
                        or row[-1] not in (None,"attached","separate")):
                    raise ValueError("Invalid gap observation")
                support = row[-1]
            else:
                current = patch(image,*rest[1:4]) if image and image[0]==t else None
                support = fingers(ref,current,down)
                if (ref is not None and current is not None and
                        motion(dict(down=down,**evidence(ref,current,down,self.contrast)))):
                    support = "attached"
            self.gaps.append([*key,support])
            if support!="separate":
                self.pair = None
                if checking_gap:
                    self.released = False
                    self.cue = None
                    if support=="attached":
                        return self.reject(t)
        return result

    def verify(self):
        super().verify()
        if self.saved_gaps is not None and self.gaps!=self.saved_gaps:
            raise ValueError("Unmatched gap history")


class Measured(Relay):
    """Read only a recent table mark or a fresh wrist fallback. Never coast."""
    def __init__(self):
        super().__init__()
        self.table = None
        self.bridged = []

    def observe(self,track,center,t,point,blade,mark,stamp):
        self.table = t if point is not None else None
        super().observe(track,center,t,point,blade,mark,stamp)

    def read(self,t,project):
        if not project:
            return super().read(t,False)
        if self.table is not None and 0<=t-self.table<.070:
            return super().read(t,False)
        if self.pending is not None and self.samples:
            when,p,estimates = self.pending
            gap = t-self.samples[-1][0]
            if 0<=t-when<.068 and 0<=gap<.17:
                self.used.append((t,when,gap,*estimates))
                return p.copy()
        return None


class FeedbackPitch(Allocation):
    """Recover lift range while a measured rise separates from the paddle."""
    def __init__(self,window,follow,center,clock,marks):
        super().__init__(window,follow)
        self.center,self.clock,self.marks = center,clock,marks
        self.recoveries = []
        self.start = None
        self.short_rise = False
        self.last_rise = None

    def __call__(self,action,offset,stride,weight):
        base = super().__call__(action,offset,stride,weight)
        now = self.clock()
        if self.start is None:
            self.start = now
        rows = self.follow.samples
        if len(rows)<2 or len(rows)!=len(self.marks):
            return base
        a,b = rows[-2:]
        if (a["point"] is None or b["point"] is None
                or not .015<b["stamp"]-a["stamp"]<.085 or not 0<=now-b["stamp"]<.065):
            return base
        dz = b["point"][2]-a["point"][2]
        if dz<-.005 and b["point"][2]>self.center[2]+.015:
            # Don't cancel a lift with a simultaneous downward shoulder
            # or elbow increment during a measured descent.
            out = base.copy()
            out[PITCH] = np.minimum(0.,base[PITCH])
            return out
        if a["sampled"]<self.start or dz<.008:
            return base
        (face0,ball0,_),(face1,ball1,_) = self.marks[-2:]
        if any(m is None for m in (face0,ball0,face1,ball1)):
            return base
        clearance = face1[1]-ball1[1]
        if clearance-(face0[1]-ball0[1])<.25*ball0[2] or clearance<1.8*ball1[2]:
            return base
        # Only relax an already raised reference toward home. Preserve
        # deliberate downward and lateral corrections from the joint learner.
        room = np.maximum(0.,-offset[PITCH])
        release = np.minimum(.40*room,np.deg2rad(.85))/stride[PITCH]
        if self.short_rise and clearance<3.8*ball1[2]:
            # A small separation leaves little time to reverse a loaded arm.
            # Don't undo an upward proposal or reuse a single camera rise.
            if self.last_rise==b["stamp"]:
                return base
            self.last_rise = b["stamp"]
            room = np.where(base[PITCH]<0.,0.,room)
            release *= .4
        out = base.copy()
        out[PITCH] = np.where(room>0.,np.maximum(base[PITCH],release),base[PITCH])
        if np.any(out!=base):
            self.recoveries.append(round(1000*(now-self.start)))
        return out
