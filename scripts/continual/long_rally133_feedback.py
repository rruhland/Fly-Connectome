"""Public correction after an observed change in vertical direction, not a scheduled cue."""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from . import long_rally133 as motor, arrival_clock as camera

ROOT = motor.ROOT
PLAN = ROOT/"REVISION.md"
BANK = ROOT/"ascent.npz"
FIT = ROOT/"ascent.json"
K = motor.K


@dataclass(frozen=True)
class Model:
    k: np.ndarray
    z: np.ndarray
    c: np.ndarray

    def read(self, x):
        width = np.array([.052,.039,.05,.47,.6,.53, .19,.2,.23,.22,.19,
                          .026,.024,.025,.026,.022, .29,.3,.29,.29,.28,.04,.037,.04,.04,.04])
        a = (self.k-x)/width
        d = np.sum(a*a,axis=1)
        count = min(len(d),156)
        i = np.argpartition(d,count-1)[:count]
        i = i[np.argsort(d[i])]
        phi = np.column_stack((np.ones(count),a[i]))
        w = np.exp(-2.15*(d[i]-d[i[0]])/max(.62,d[i[count//2]]))/(1.+self.c[i]/22.)
        ridge = np.diag([0.]+[.025]*6+[.13]*5+[.61]*5+[.095]*5+[.49]*5)
        h = np.linalg.solve(phi.T@(phi*w[:,None])+ridge,np.eye(len(ridge))[0])
        return ((phi@h)*w)@self.z[i],dict(distance=d[i[0]],cost=np.median(self.c[i[:20]]))


def load(files):
    files.update([PLAN,Path(__file__),BANK,Path(camera.__file__),Path(motor.__file__)])
    with np.load(BANK) as z:
        return [Model(z["k"+s],z["z"+s],z["c"+s]) for s in ("0","1")]


class Rising:
    """One late decision at a shared public prefix. No observation after it is needed."""
    def __init__(self,prior,forecast):
        self.frames = []
        self.prior = prior
        self.f = np.array(forecast)
        self.fall = self.done = False
        self.rise = None
        self.first = None

    def step(self,x,q):
        if self.done:
            return None
        k = len(self.frames)
        self.frames.append(x)
        if k==K:
            optical = motor.wide.vision.glimpse(self.f,self.frames)
            self.first = self.f if optical is None else self.prior.eye.predict(optical)
        if x is None or x[4]>=-.85 or x[1]<-1.39:
            return None
        self.fall |= x[5]<-.3
        if k>K and self.fall and x[5]>.3 and self.rise is None:
            self.rise = k
        if self.rise is None or k<self.rise+3:
            return None
        front = q[0]*np.sign(self.first[0])>.42
        if front and self.first[1]>1.13 and k<self.rise+7:
            return None
        if x[2]<.80:
            return None
        self.done = True
        try:
            fresh = camera.flight(x,True)[0]
        except ValueError:
            return None
        if not (.13<=fresh[2]<.44 and .78<fresh[1]<1.51 and fresh[4]<-1.3):
            return None
        fresh[2] += k/60.
        return k,fresh


def address(f,k,q,prev,ref,last,step):
    a,sign,_ = motor.key(f,q,prev,ref,last,step)
    a[2] -= (k-K)/60.
    return a,sign,int(a[6]>.42)


def read(models,limits,f,k,q,prev,ref,last):
    x,side,i = address(f,k,q,prev,ref,last,limits[0])
    z,info = models[i].read(x)
    z[:5] = motor.wide.reflect(z[:5],side)
    z[5:10] *= [side,1.,1.,1.,side]
    translated = np.array(f)
    translated[2] -= (k-K)/60.
    tape = motor.rates(z,translated,ref,last,limits)
    return tape,dict(k=k,code=z,front=i,address=x,f=f,**info)


class Player:
    def __init__(self,models,prior,limits,forecast,previous,last,*,stale=False):
        self.models,self.prior = models,prior
        self.limits = np.asarray(limits)[:,:5]
        self.previous,self.last = np.array(previous)[:5],np.array(last)[:5]
        self.look = Rising(prior,forecast)
        self.stale = stale
        self.info = None
        self.k = 0

    def step(self,x,q,ref,old):
        k = self.k
        self.k += 1
        q,ref = np.asarray(q)[:5],np.asarray(ref)[:5]
        if self.info is None:
            pulse = self.look.step(x,q)
            if pulse is not None:
                _,fresh = pulse
                f = self.look.first if self.stale else fresh
                self.tape,self.info = read(self.models,self.limits,f,k,q,self.previous,ref,self.last)
                self.info.update(first=self.look.first,fresh=fresh)
                self.guard = motor.wide.support.Floor(self.prior.body,self.limits,self.previous)
        u = np.asarray(old)[:5]
        if self.info is not None:
            u = self.guard.issue(q,ref,self.tape[k-self.info["k"]])
        self.previous,self.last = q,u
        return u
