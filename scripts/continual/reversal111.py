"""Associate a fast incoming track across missing side marks, for simulation.

A rapid reversal remains compatible with a held ball. No device interface.
"""
from collections import deque
from math import isfinite


class Detector:
    def __init__(self,require_impulse=True):
        self.impulse=require_impulse
        self.wrist=self.side=self.recent=None
        self.candidates=deque(maxlen=6)
        self.latest=None

    def push(self,frames,blade,now):
        if blade is None:
            self.wrist=self.side=self.recent=None
            self.candidates.clear()
            return
        if not isfinite(now) or not 40.<blade[2]<184.:
            raise ValueError("invalid register")
        scale=.076/blade[2]
        for f in frames:
            if (f.processed is None or not f.stamp<=f.processed<=now or
                    self.latest is not None and f.stamp<=self.latest):
                raise ValueError("camera availability")
            self.latest=f.stamp
            if f.wrist is not None and not f.wrist_repeated:
                t=f.wrist_stamp
                if (t is None or f.wrist_processed is None or
                       not t<=f.wrist_processed<=now or self.wrist is not None and t<=self.wrist[0]):
                    raise ValueError("wrist availability")
                _,y,r=f.wrist
                if not all(map(isfinite,(y,r))) or r<=0:
                    raise ValueError("invalid wrist mark")
                if self.wrist:
                    last,h,diam=self.wrist
                    if .010<=t-last<=.089 and y-h>.38*min(r,diam):
                        self.recent=t
                self.wrist=t,y,r
            if f.ball is None or f.face is None:
                continue
            if not all(map(isfinite,(*f.face,*f.ball))):
                raise ValueError("nonfinite centers")
            y=(blade[1]-f.ball[1])*scale
            x=(f.ball[0]-blade[0])*scale
            r=f.ball[2]*scale
            if not (-.005<y<.32 and abs(x)<.13 and .012<=r<=.046):
                continue
            if self.side:
                t,old,u=self.side
                dt=f.stamp-t
                if .010<=dt<=.09 and abs(x-u)<.008+.65*dt:
                    v=(y-old)/dt
                    if -3.8<v<-.52:
                        self.candidates.append((f.stamp,t+.5*dt,v,x))
            self.side=f.stamp,y,x

    def read(self,cue):
        if cue is None:
            return
        t,h,v,d=cue.stamp,cue.height,cue.speed,cue.dt
        if not (all(map(isfinite,(t,h,v,d,cue.lateral))) and .010<=d<=.100 and
                v>.18 and v*d>.005 and -.005<h-v*d<.095 and .018<h<.195):
            return
        eligible=[]
        for then,mid,speed,x in self.candidates:
            span=t-.5*d-mid
            if (not 0.<t-then<=.14 or then>t-d+1.e-7 or not .01<span<=.16 or
                    abs(cue.lateral-x)>.018+.50*(t-then) or self.recent is None or
                    not -.055<=self.recent-then<=.070):
                continue
            margin=(v-speed)-2.*9.81*span-.18
            if not self.impulse or margin>0.:
                eligible.append((margin,then,span,speed,v))
        if eligible:
            return max(eligible)
