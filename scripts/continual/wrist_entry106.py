"""Learn one view from another. Public, inert numerical marks only."""
from collections import deque
from math import isfinite
from statistics import median


def bearing(y):
    # Approximate pinhole basis in the rotated 480 x 640 wrist camera.
    if not isfinite(y) or not 0.<=y<640.:
        raise ValueError("Expected an upright wrist observation")
    z=(319.5-y)/245.
    return (z+.47)/(1.-.47*z)


class Transfer:
    """Small online affine residual, fitted on completed pairs only."""
    def __init__(self,prior,mode="carry"):
        if (mode not in ("carry","frozen","reverse") or len(prior)!=2
                or not all(map(isfinite,prior)) or not .05<prior[1]<.35):
            raise ValueError("bad registration")
        self.prior=tuple(map(float,prior))
        self.mode=mode
        self.bias=self.slope=0.
        self.updates=0

    def save(self):
        return [self.bias,self.slope,self.updates]

    def read(self,x):
        sign=-1. if self.mode=="reverse" else 1.
        return self.prior[0]+x*self.prior[1]+sign*(self.bias+(x-.8)*self.slope)

    def lesson(self,x,observed,weight):
        if not all(map(isfinite,(x,observed,weight))) or not 0.<weight<=1.:
            raise ValueError("bad exposure pair")
        error=observed-self.read(x)
        if self.mode!="frozen" and abs(error)<.10:
            # A placement error appears mostly as an offset. The smaller
            # scale term only changes with observations off center.
            applied=weight*max(-.036,min(.036,error))/(1.+.56*(x-.8)**2)
            self.bias=max(-.052,min(.052,self.bias+.32*applied))
            self.slope=max(-.048,min(.048,self.slope+.17*(x-.8)*applied))
            self.updates+=1
        return error


class Entry:
    """A camera observation predictor, never an authorization or actual release test."""
    def __init__(self,memory):
        self.memory=memory
        self.left=deque(maxlen=5)
        self.lock=None
        self.pending=deque()
        self.samples=[]
        self.wrist=self.side=-float("inf")
        self.depart=False

    def _update(self,stamp,x,y,r,missing):
        z=bearing(y)
        if self.left and stamp-self.left[-1][0]>.115:
            self.left.clear()
            self.lock=None
            self.depart=False
        if self.left:
            t,_,_,old,_,_=self.left[-1]
            dt=stamp-t
            while self.pending and self.pending[0][0]<=stamp:
                s,g=self.pending.popleft()
                if t<=s and .010<dt<.085:
                    value=old+(z-old)*((s-t)/dt)
                    weight=.23 if abs(z-old)<.035 else .62
                    error=self.memory.lesson(value,g,weight)
                    self.samples.append([s,value,g,error])
        self.left.append((stamp,x,y,z,r,missing))
        a=list(self.left)[-4:]
        if (len(a)>=4 and a[-1][0]-a[0][0]>=.065 and all(u[5] for u in a)
                and max(p[1] for p in a)-min(p[1] for p in a)<.29*r
                and max(p[2] for p in a)-min(p[2] for p in a)<.31*r):
            self.lock=(stamp,median(p[1] for p in a),median(p[3] for p in a),r)
            self.depart=False
        self.wrist=stamp

    def step(self,frames,blade,now,accepted):
        # The first seen side mark supplies actual lateral and vertical position.
        # Use earlier wrist change only when the side view lacks its own history.
        if blade is None or not 45.<blade[2]<178.:
            self.lock=None
            self.pending.clear()
            self.left.clear()
            return
        latest=None
        for f in frames:
            if not self.side<f.stamp<=f.processed<=now:
                raise ValueError("unavailable side image")
            self.side=f.stamp
            if f.face is not None and f.ball is not None:
                h=.076*(f.face[1]-f.ball[1])/blade[2]
                right=.076*(f.ball[0]-f.face[0])/blade[2]
                if .035<h<.312 and abs(right)<.085 and .16*blade[2]<f.ball[2]<.53*blade[2]:
                    self.pending.append((f.stamp,h))
                    if f.stamp==accepted:
                        latest=f,h,right
            if f.wrist is None or f.wrist_repeated:
                continue
            if not self.wrist<f.wrist_stamp<=f.wrist_processed<=now:
                raise ValueError("unavailable wrist image")
            x,y,r=f.wrist
            if not 7.<r<68.:
                continue
            self._update(f.wrist_stamp,x,y,r,f.ball is None)
        if not latest or self.lock is None or len(self.left)<3 or self.depart:
            return
        f,h,right=latest
        (s0,x0,z0,r0)=self.lock
        (a,xa,_,za,_,_),(b,xb,_,zb,rb,_),(t,x,_,z,r,_)=list(self.left)[-3:]
        if not (0.<t-s0<.36 and .010<t-b<.090 and .010<b-a<.090
                and abs(f.stamp-t)<.058 and abs(right)<.062 and abs(x-x0)<1.35*r0
                and .75*r0<r<2.*r0 and .72<r/rb<1.5 and 0.<=now-t<.115):
            return
        ya,yb,y,held=map(self.memory.read,(za,zb,z,z0))
        prev=(yb-ya)/(b-a)
        current=(y-yb)/(t-b)
        velocity=(y-ya)/(t-a)
        if not (.045<held-y<.50 and -4.3<current<-.46 and -3.9<prev<-.16
                and current<prev+.46 and .052<h<.304
                and abs(y+velocity*(f.stamp-t)-h)<.034+.030*abs(velocity)):
            return
        self.depart=True
        return (f.stamp,h,current,t-b,right,0.)
