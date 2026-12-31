"""CL2053. Live target independent of a hit and derived only from entering optical packets."""
import numpy as np

from . import arrival_clock as cam

K = 4
WIDTH = np.array([.06, .06, .045, .35, .55, .55])
D = 28


def proper(x):
    return (x is not None and len(x)==6 and np.isfinite(x).all() and
            -8.5<x[4]<-1.3 and -.80<x[1]<.41 and .775<x[2]<1.8)


def glimpse(f, packets):
    """Make a key from public information at most four ticks into a movement."""
    if len(packets)<K+1:
        return None
    first,x=packets[0],packets[K]
    if not (proper(first) and proper(x) and np.all(np.isfinite(f))):
        return None
    if not (.2<f[2]<.74 and f[4]<-1.2 and f[1]<1.58):
        return None
    a,b=np.array(first),np.array(x)
    z,bounce=cam.flight(b)
    if not bounce:
        return None
    z[2]+=K/60.
    # The lateral coordinates become left-right equivariant.
    s=-1. if f[0]<0. else 1.
    sides=np.array([s,1.,1.,s,1.,1.])
    raw=((b-a)[:3]*(60./K)-b[3:])*sides[3:]
    mid=packets[2]
    acc=np.zeros(3) if not proper(mid) else (b[:3]-2*np.array(mid)[:3]+a[:3])*sides[:3]
    correction=(z-np.asarray(f))*sides/WIDTH
    g=(z*sides-[.2,.98,.41,.15,-3.55,0.])/[.16,.12,.1,.6,1.,1.]
    key=np.r_[1.,g,correction,raw/[.2,.35,.55],acc/[.008,.015,.01],
              (b[1]+.2)/.06,(b[2]-1.01)/.12,bounce/.22,
              correction[2]*g[[1,2,4,5]],g[4]*g[[1,5]]]
    assert key.size==D
    return z,sides,np.clip(key,-5.,5.)


def teacher(k, packet):
    """A late packet, sampled upstream. Do not hallucinate a stationary observation."""
    if packet is None or not np.isfinite(packet).all() or k<=K:
        return None
    x,y,z,u,v,w=packet
    if not (-1.307<y<=-1.155 and -8.5<v<-1.25 and .754<z<1.7):
        return None
    observed,_=cam.flight(packet,bounced=w>.08)
    observed[2]+=k/60.
    if not (.18<observed[2]<.85):
        return None
    return observed


class Readout:
    def __init__(self):
        self.w=np.zeros((D,6))
        self.cov=np.eye(D)/6.
        self.n=0

    def predict(self, state):
        g,side,x=state
        return g+np.clip(x@self.w,-2.,2.)*WIDTH*side

    def learn(self, state, later):
        if state is None or later is None:
            return False
        z,side,x=state
        target=(later-z)*side/WIDTH
        if not np.isfinite(target).all():
            return False
        p=self.cov@x
        error=np.clip(target-x@self.w,-1.6,1.6)
        self.w+=np.outer(p/(1.+p@x),error)
        self.cov-=np.outer(p,p)/(1.+p@x)
        self.n+=1
        return True


class Episode:
    """Estimate once and learn once per public cue, without access to future samples."""
    def __init__(self, model, f, update=True):
        self.model=model
        self.update=update
        self.f=np.asarray(f).copy()
        self.samples=[]
        self.key=None
        self.target=None

    def read(self, packet):
        k=len(self.samples)
        self.samples.append(packet)
        if k==K:
            self.key=glimpse(self.f,self.samples)
            if self.key is not None:
                return self.model.predict(self.key)
        if k>K and self.target is None:
            self.target=teacher(k,packet)
            if self.update:
                self.model.learn(self.key,self.target)
        return None
