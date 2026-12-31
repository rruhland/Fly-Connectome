"""CL2003. Receipt-only motion forecasts. Python standard library, no transport.

All public inputs use seconds and nominal encoder counts measured from Ready.
At each step issue first, then measure. Use a frozen snapshot per open rollout.
"""
from dataclasses import dataclass, field
from math import isfinite

FPS=30.
KNOTS=9
ZERO=(0.,0.,0.)


def values(x,n=3):
    if len(x)!=n or not all(isfinite(y) for y in x):
        raise ValueError("Invalid numeric vector")
    return tuple(float(y) for y in x)


def add(a,b):
    return tuple(u+v for u,v in zip(a,b,strict=True))


def sub(a,b):
    return tuple(u-v for u,v in zip(a,b,strict=True))


def dot(a,b):
    return sum(u*v for u,v in zip(a,b,strict=True))


class Curve:
    """Relative position as the sum of step responses to accepted increments."""
    def __init__(self,prior,*,split=False,strength=256.):
        if not isfinite(strength) or strength<=0. or len(prior)!=3:
            raise ValueError("Invalid arm prior")
        self.split=bool(split)
        self.width=2*KNOTS-1 if self.split else KNOTS
        self.weights=[]
        for row in prior:
            coeff=list(values(row,KNOTS))
            self.weights.append(coeff+coeff[:-1] if split else coeff)
        self.cov=[[[float(i==j)/strength for i in range(self.width)]
                   for j in range(self.width)] for _ in ZERO]
        self.n=0

    def features(self,issues,at):
        out=[[0.]*self.width for _ in ZERO]
        for sent,d in issues:
            if sent>at:
                raise ValueError("Forecast before the receipt")
            t=min(KNOTS,FPS*(at-sent))
            left=int(t)
            frac=t-left
            for j,step in enumerate(d):
                if not step:
                    continue
                # Only transients split with direction. Hold gain stays tied.
                start=KNOTS if self.split and step>0 else 0
                if left==KNOTS:
                    out[j][KNOTS-1]+=step
                else:
                    if left>0:
                        out[j][start+left-1]+=step*(1.-frac)
                    out[j][KNOTS-1 if left==KNOTS-1 else start+left]+=step*frac
        return out

    def predict(self,issues,at):
        return tuple(dot(x,w) for x,w in zip(self.features(issues,at),self.weights,strict=True))

    def observe(self,issues,at,position):
        position=values(position)
        for x,w,p,y in zip(self.features(issues,at),self.weights,self.cov,position,strict=True):
            if not any(x):
                continue
            d=[dot(r,x) for r in p]
            z=1.+dot(x,d)
            if z<=0. or not isfinite(z):
                raise ValueError("Invalid response confidence")
            error=y-dot(x,w)
            for i,v in enumerate(d):
                g=v/z
                w[i]+=g*error
                p[i]=[q-g*u for q,u in zip(p[i],d,strict=True)]
        self.n+=1


@dataclass
class Delay:
    """Per-joint lag and offset, fit on completed observations only."""
    count: int=0
    sums: list=field(default_factory=lambda:[[0.]*8 for _ in ZERO])
    squared: list=field(default_factory=lambda:[[0.]*8 for _ in ZERO])

    def estimate(self,axis):
        if not self.count:
            return 4,0.
        mean=[v/self.count for v in self.sums[axis]]
        loss=[q/self.count-b*b for b,q in zip(mean,self.squared[axis],strict=True)]
        k=min(range(8),key=lambda i:(loss[i],abs(3-i)))
        return k+1,mean[k]

    def predict(self,levels):
        out=[]
        for j in range(3):
            lag,offset=self.estimate(j)
            out.append((levels[-lag][j] if len(levels)>=lag else 0.)+offset)
        return tuple(out)

    def observe(self,levels,position):
        for j,y in enumerate(values(position)):
            for d in range(8):
                err=y-(levels[-1-d][j] if d<len(levels) else 0.)
                self.sums[j][d]+=err
                self.squared[j][d]+=err**2
        self.count+=1


class Response:
    """Track one trial in the local frame. The motion forecast uses no next reading."""
    def __init__(self,prior,ref,time):
        if not isfinite(time):
            raise ValueError("Missing read time")
        self.model=prior
        self.start=values(ref)
        self.time=time
        self.previous=ZERO
        self.pending=None
        self.issues=[]
        self.levels=[]

    def acknowledge(self,ref,sent):
        if self.pending is not None or not self.time<=sent or not isfinite(sent):
            raise ValueError("Missing feedback or invalid acknowledgment")
        level=sub(values(ref),self.start)
        self.issues.append((sent,sub(level,self.previous)))
        self.levels.append(level)
        self.previous=level
        self.pending=sent

    def predict(self,deadline):
        if self.pending is None or not self.pending<=deadline or not isfinite(deadline):
            raise ValueError("Missing receipt or invalid prediction horizon")
        return self.model.predict(self.issues,deadline)

    def feedback(self,position,observed,*,learn=True):
        if (self.pending is None or not isfinite(observed) or observed<=self.time
                or self.pending>observed):
            raise ValueError("Out-of-order measurement")
        if learn:
            self.model.observe(self.issues,observed,values(position))
        self.time=observed
        self.pending=None
