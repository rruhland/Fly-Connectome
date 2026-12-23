"""Two exposure profiles for early release cues in offline Ready comparisons."""
import cv2
import numpy as np

from .bounce_carry import evidence
from .bounce_edge import Edge, edge
from .bounce_scene import IDENTITY


def change(start,end):
    if start is None or end is None or start[2]@end[2]<.85:
        return None
    return np.array([end[0]-start[0],end[1]-start[1]])


def patch(frame,x,y,r):
    """Register a local grayscale strip, marking clipped rows as invalid."""
    if frame is None or frame[1] is None or frame[2] is None or r<10.:
        return None
    _,image,m = frame
    if m.shape==(2,3):
        m = np.vstack((m,[0.,0.,1.]))
    k = 16./r
    warp = np.array([[k,0.,36.-x*k],[0.,k,56.-y*k],[0.,0.,1.]])@m
    if not np.isfinite(warp).all() or abs(np.linalg.det(warp))<1.e-8:
        return None
    coords = np.linalg.solve(warp,np.array([[0.,72.,0.,72.],[0.,0.,88.,88.],[1.]*4]))
    if np.any(coords[2]<=1.e-6):
        return None
    u,v = coords[:2]/coords[2]
    if min(u)<1 or max(u)>=image.shape[1]-1 or max(v)>=image.shape[0]-1:
        return None
    # Locate the first completely visible row near the top of the sensor.
    first = 0
    if min(v)<1:
        boundary = coords[1]-coords[2]
        if min(boundary[2:])<=0:
            return None
        above = np.maximum(0.,-boundary[:2])
        first = int(np.ceil(88*np.max(above/(boundary[2:]+above))))
    if first>29:
        return None
    return cv2.warpPerspective(image,warp,(73,89)),first


def fingers(before,after,down):
    """Look for support stationary or retreating relative to the falling ball."""
    if before is None or after is None:
        return None
    a,top = before
    b,clip = after
    signals = []
    # The center of the ball is at (36,56). Keep all templates off the ball.
    for left,right,start,end in ((8,64,14,36),(6,20,27,53),(53,67,27,53)):
        start = max(start,top,clip)
        if end-start<9:
            continue
        template = a[start:end,left:right]
        if template.std()<7.:
            continue
        low = max(clip,start-14)
        high = min(89,end+round(16*down)+4)
        scores = cv2.matchTemplate(b[low:high,left-3:right+3],template,cv2.TM_CCOEFF_NORMED)
        line = scores.max(axis=1)
        dy = np.arange(len(line))+low-start
        fixed = line[dy<=max(1,round(4*down))]
        moving = line[abs(dy-round(16*down))<=2]
        if not len(fixed) or not len(moving):
            continue
        signals.append((float(fixed.max()),float(moving.max())))
    if any(b>.78 and b-a>.045 for a,b in signals):
        return "attached"
    if any(a>.87 and a-b>.07 for a,b in signals):
        return "separate"
    return None


class Smear(Edge):
    """Compare widening silhouettes with the last stable pair before a fall."""
    def __init__(self,blade,timing,rule="dual",**options):
        super().__init__(blade,timing=timing,**options)
        if rule not in ("dual","single","fast","guard","veto","flank","check","screen"):
            raise ValueError("Unknown profile rule")
        self.rule = rule
        self.wrist_color = self.seed = None
        self.probes = []
        self.grip = None
        self.rejections = 0
        self.blocked = []

    def observe(self,t,mark,wrist,blade):
        if self.released:
            self.wrist_color = None
            return super().observe(t,mark,wrist,blade)
        frame,color,other = self.frame,self.color,self.wrist_color
        self.wrist_color = None
        stamp = self.timing[-1][0] if self.timing and self.timing[-1] is not None else None
        hold,previous = self.held,self.rest
        pending = self.pending is not None
        value = super().observe(t,mark,wrist,blade)
        if (self.rule in ("check","screen") and self.released and not pending
                and previous is not None and mark is not None and self.grip is not None):
            _,x,y,r,*_ = previous
            down = (mark[1]-y)/r
            if .25<down<1.8 and fingers(self.grip,patch(frame,x,y,r),down)=="attached":
                # Discard a coupled movement before the first command only.
                # Acquire a new held reference, as in the ordinary Carry check.
                self.blocked.append(t)
                self.released = False
                self.cue = self.grip = self.rest = self.held = self.radius = self.seed = None
                self.anchor = self.previous = self.last_wrist = None
                self.history.clear()
                self.samples.clear()
                return None
        if self.released or self.rest is None or pending or self.pending is not None:
            self.seed = None
            return value
        if t==self.rest[0] and self.rule in ("guard","veto","flank","check","screen"):
            self.grip = patch(frame,*self.rest[1:4])
        if self.rule=="screen":
            return value
        if (frame is None or frame[0]!=t or color is None or wrist is None or stamp is None
                or abs(t-stamp)>.055 or blade is None or self.radius is None
                or self.skipped and self.skipped[-1]==t):
            return value
        when,x,y,r,by,(u,v,a) = self.rest
        if t==when:
            self.seed = when,stamp,edge(color,frame[2],x,y,r),edge(other,IDENTITY,u,v,a)
            return value
        if (self.seed is None or previous is None or self.seed[0]!=when
                or not .015<t-when<.122 or not .015<stamp-self.seed[1]<.128
                or abs(blade[1]-by)>.24*r or abs(wrist[0]-u)>.50*a
                or not .70*a<wrist[2]<1.42*a):
            return value
        table = change(self.seed[2],edge(color,frame[2],x,y,r))
        if table is None:
            return value
        shift,width = table
        wd = (wrist[1]-v)/a
        if (not .16<shift<1.18 or width<.12 or not .06<wd<1.9
                or shift-(blade[1]-by)/r<.15):
            return value
        if mark is not None and (abs(shift-(mark[1]-y)/r)>.30 or abs(mark[0]-x)>.45*r):
            return value
        probe = evidence(hold,frame,(x,y+shift*r,r)) if hold is not None else None
        if probe is not None and self.challenge(probe):
            return value
        arm = change(self.seed[3],edge(other,IDENTITY,u,v,a))
        self.probes.append([round(t,5),shift,width,wd,None if arm is None else arm.tolist()])
        if self.rule!="single":
            if arm is None or not .075<arm[0]<1.25 or arm[1]<.08 or abs(arm[0]-wd)>.33:
                return value
            if self.rule=="fast" and (width+arm[1]<.44 or min(width,arm[1])<.13):
                return value
            if self.rule in ("guard","veto","flank","check"):
                status = fingers(self.grip,patch(frame,x,y,r),shift)
                if (status=="attached" or self.rule!="veto" and status!="separate"
                        or self.rule in ("guard","check") and width+arm[1]<.44):
                    self.rejections += 1
                    return value
        self.released = True
        self.cue = "smear"
        return float((self.blade[1]-y-shift*r)*.020/self.radius-.026)
