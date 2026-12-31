"""CL2133. Public direct joint movement from practice with a measured response."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from . import rally_action91 as wide

ROOT = Path("artifacts/cl2133_long_rally")
K = wide.K
# Match both available distance and ongoing joint motion.
WIDTH = np.array([.050,.038,.068,.45,.58,.64, .28,.32,.40,.36,.26,
                  .052,.052,.05,.050,.053, .43,.43,.51,.41,.38, .097,.088,.098,.093,.095])


def key(f,q,prev,ref,last,step):
    q = np.array(q)
    front = q[0]*np.sign(f[0])>.34
    # Separate the two sides of the reachable workspace. A high forehand starts
    # with a folded elbow, a wide forehand with the elbow already open.
    front = bool(front and (q[2]>-.85 or q[1]>-.79))
    side = -1. if f[0]<0. else 1.
    axes = np.array([side,1.,1.,1.,side])
    a = np.asarray(f)*[side,1.,1.,side,1.,1.]
    a[2] -= K/60.
    x = np.r_[a,wide.reflect(q,side),(q-prev)*axes,wide.reflect(ref,side),last*step*axes]
    return x,side,int(front)


def rates(code, f, ref, last, limits):
    """Decode the practiced terminal position and velocity with continuous bends."""
    step,lo,hi = limits
    length = np.clip(60.*f[2]-K+code[10],7.,39.)
    t = np.arange(47-K)
    start = wide.response.ramp(t,2.)
    end = wide.response.ramp(t-length+5.5,4.)
    stop = wide.response.ramp(t-length-1.,3.)
    initial = np.asarray(last)*step
    speed = code[5:10]
    transit = (code[:5]-ref-3.5*speed-initial)/(length-4.5)
    path = (ref+(t-start)[:,None]*initial+(start-end)[:,None]*transit
            +(end-stop)[:,None]*speed)
    return np.clip(np.diff(np.clip(path,lo,hi),axis=0)/step,-.8,.8)


@dataclass(frozen=True)
class Map:
    keys: np.ndarray
    values: np.ndarray
    costs: np.ndarray

    def read(self, x, side):
        a = (self.keys-x)/WIDTH
        d = np.sum(a*a,axis=1)
        n = min(len(d),128)
        i = np.argpartition(d,n-1)[:n]
        i = i[np.argsort(d[i])]
        phi = np.column_stack((np.ones(n),a[i]))
        w = np.exp(-2.35*(d[i]-d[i[0]])/max(.65,d[i[n//2]]))/(1.+self.costs[i]/22.)
        ridge = np.diag([0.]+[.036]*6+[.38]*5+[.74]*5+[.48]*5+[.83]*5)
        h = np.linalg.solve(phi.T@(phi*w[:,None])+ridge,np.eye(len(ridge))[0])
        z = ((phi@h)*w)@self.values[i]
        z[:5] = wide.reflect(z[:5],side)
        z[5:10] *= [side,1.,1.,1.,side]
        return z,dict(distance=d[i[0]],cost=np.median(self.costs[i[:20]]))


def load(files, name="pilot", response=True):
    file = ROOT/f"{name}.npz"
    files.update([Path(__file__),file,Path(wide.__file__)])
    prefix = "delivered" if response else "direct"
    with np.load(file) as data:
        return [Map(data["k"+s],data[prefix+s],data["c"+prefix+s]) for s in ("0","1")]


class Player:
    def __init__(self,bank,prior,limits,forecast,previous,last):
        self.bank = bank
        self.prior = prior
        self.limits = np.asarray(limits)[:,:5]
        self.f = np.array(forecast)
        self.previous = np.asarray(previous)[:5]
        self.last = np.asarray(last)[:5]
        self.guard = wide.support.Floor(prior.body,self.limits,self.previous)
        self.frames = []
        self.info = None

    def step(self,x,q,ref,old):
        k = len(self.frames)
        if k>=46:
            return old
        self.frames.append(x)
        q,ref = np.array(q[:5]),np.array(ref[:5])
        if k<K:
            u = np.asarray(old)[:5]
            self.guard.base.previous = q.copy()
        else:
            if k==K:
                optical = wide.vision.glimpse(self.f,self.frames)
                f = self.f if optical is None else self.prior.eye.predict(optical)
                a,side,front = key(f,q,self.previous,ref,self.last,self.limits[0])
                z,info = self.bank[front].read(a,side)
                self.info = dict(code=z,address=a,f=f,front=front,**info)
                self.tape = rates(z,f,ref,self.last,self.limits)
            u = self.guard.issue(q,ref,self.tape[k-K])
        self.previous,self.last = q,u
        return u
