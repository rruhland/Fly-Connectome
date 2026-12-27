"""CL1832. Learn the change from a two-interval velocity to a recent velocity."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Point:
    stamp: float
    y: float
    z: float


def secant(a,b):
    dt = b.stamp-a.stamp
    return (b.z-a.z)/dt


def inputs(v,prior,dt):
    return np.array([dt/.064,np.clip((v-prior)/.50,-2.,2.)])


class Estimator:
    def __init__(self):
        self.xx = np.eye(2)
        self.xy = np.zeros(2)
        self.n = 0

    def fit(self,p,a,b,c):
        if not all(.015<=v.stamp-u.stamp<=.05 for u,v in ((p,a),(a,b),(b,c))):
            return
        if not all(-4.<secant(u,v)<-.15 for u,v in ((p,a),(a,b),(b,c))):
            return
        dt = c.stamp-a.stamp
        if .04<=dt<=.085:
            x = inputs(secant(a,c),secant(p,a),dt)
            self.xx += np.outer(x,x)
            self.xy += x*np.clip(secant(b,c)-secant(a,c),-.5,.5)
            self.n += 1

    def correct(self,v,prior,dt,method):
        if method=='secant':
            return v
        if method=='gravity':
            return v-9.81*dt/4.
        if method not in ('carry','reset'):
            raise ValueError(method)
        x = inputs(v,prior,dt)
        return v+float(np.clip(x@np.linalg.solve(self.xx,self.xy),-.45,.45))


class Descent:
    """Timestamps and accepted positions only. No rejected or synthetic positions."""
    def __init__(self,weights,method):
        self.weights = weights
        self.method = method
        self.recent = []
        self.pending = None
        self.events = []

    def read(self,t,pos,rejected,paired,active,now,ordinary):
        if t>now:
            raise ValueError('Undelivered image')
        if pos is None or rejected:
            self.pending = self.recent[-2:] if active and rejected and len(self.recent)>=2 else None
            self.recent = []
            return
        c = Point(t,*pos)
        if self.recent and not .015<=t-self.recent[-1].stamp<=.05:
            self.recent.clear()
        self.recent = (self.recent+[c])[-4:]
        if len(self.recent)==4:
            self.weights.fit(*self.recent)
        earlier,self.pending = self.pending,None
        if ordinary or not (paired and active and earlier):
            return
        p,a = earlier
        dt = t-a.stamp
        if not (.04<=dt<=.085 and abs(c.y-a.y)<.033 and now-1/30-a.stamp<=.12000001):
            return
        v,prior = secant(a,c),secant(p,a)
        if not (-4.<v<-.15 and -4.<prior<-.15):
            return
        value = self.weights.correct(v,prior,dt,self.method)
        dy = (c.y-a.y)/dt
        if not (-4.<value<0 and dy**2+value**2<=16.):
            return
        self.events.append(dict(t=t,source=a.stamp,velocity=value,raw=v,n=self.weights.n))
        return dict(y=c.y,z=c.z,vy=dy,vz=value)
