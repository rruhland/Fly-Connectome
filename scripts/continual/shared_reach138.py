"""A direct public readout of practiced preparation and contact movements."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from . import long_rally133 as servo
from . import shared_reach138_belief as forecast

ROOT = Path("artifacts/cl2138_shared_reach")
STEP = servo.K
AXES = np.array([-1.,1.,1.,1.,-1.])
AIM = np.array([-1.,1.,1.,-1.,1.,1.])


def mirror(f):
    return f*AIM if f[0]<0 else f.copy()


def direction(f):
    return -1. if f[0]<0. else 1.


@dataclass(frozen=True)
class Prepare:
    keys: np.ndarray
    advantage: np.ndarray
    pose: np.ndarray
    score: np.ndarray

    def utility(self,distribution):
        # The observed vertical speed and height help distinguish replies at the
        # same table location whose remaining slopes differ.
        a = (self.keys-distribution)/[.065,.042,.080,.89,1.0,.64,.95]
        d = np.sum(a*a,axis=1)
        idx = np.argpartition(d,47)[:48]
        q = np.exp(-(d[idx]-d[idx].min())/(2.*np.clip(np.median(d[idx])/6.,.35,1.35)))
        return q@self.advantage[idx]/q.sum()

    def posture(self,distribution,front):
        i = int(front)
        a = (self.keys[:,:6]-distribution[:6])/[.095,.071,.15,1.3,1.5,1.]
        d = np.sum(a*a,axis=1)
        idx = np.argpartition(d,95)[:96]
        phi = np.column_stack((np.ones(len(idx)),a[idx]))
        w = np.exp(-(d[idx]-d[idx].min())/1.10)*self.score[i,idx]
        ridge = np.diag([0.,.52,1.,1.8,2.8,3.,2.3])
        h = np.linalg.solve(phi.T@(phi*w[:,None])+ridge,np.eye(7)[0])
        return ((phi@h)*w)@self.pose[i,idx]

    def read(self,forecast,ref):
        s = direction(forecast)
        distribution = np.r_[mirror(forecast),ref[0]*s]
        value = self.utility(distribution)
        front = bool(value>.12)
        return front,servo.wide.reflect(self.posture(distribution,front),s),value


class Ready:
    """Acceleration-limited approach to a learned distribution of joint positions."""
    def __init__(self,model,f,limits,ref,last):
        self.front,self.goal,self.value = model.read(f,ref)
        self.last = np.asarray(last)[:5]
        self.limits = np.asarray(limits)[:,:5]
        self.goal = np.clip(self.goal,*self.limits[1:])

    def issue(self,ref):
        step,lo,hi = self.limits
        ref = np.asarray(ref)[:5]
        speed = step*self.last
        wanted = self.goal-ref
        cap = np.minimum(.045,np.sqrt(.018*abs(wanted)))
        speed += np.clip(np.clip(.45*wanted,-cap,cap)-speed,-.011,.011)
        self.last = np.clip((np.clip(ref+speed,lo,hi)-ref)/step,-.8,.8)
        return self.last


@dataclass(frozen=True)
class Bank:
    keys: np.ndarray
    values: np.ndarray
    cost: np.ndarray

    def read(self,f,q):
        # Interpolate the inverse directly. The readout has no simulator, reach
        # optimization, training history indices or grading loop.
        key = np.r_[f,q]
        scale = np.array([.054,.040,.076,.63,.86,.64,.71,.73,.72,.90,.68])
        a = (self.keys-key)/scale
        d = (a*a).sum(1)
        n = min(104,len(d))
        idx = np.argpartition(d,n-1)[:n]
        phi = np.column_stack((np.ones(n),a[idx]))
        w = np.exp(-2.6*(d[idx]-d[idx].min())/max(.50,np.median(d[idx])))/(1.+self.cost[idx]/16.)
        ridge = np.diag([0.,.025,.025,.042,.04,.08,.036]+[.50]*5)
        h = np.linalg.solve(phi.T@(phi*w[:,None])+ridge,np.eye(12)[0])
        return ((phi@h)*w)@self.values[idx]


def target(f,ref,front):
    s = direction(ref if front else f)
    a = mirror(f) if not front else f*AIM if s<0 else f.copy()
    a[2] -= STEP/60.
    return a,servo.wide.reflect(ref,s),s


def restore(z,s):
    value = z.copy()
    value[:5] = servo.wide.reflect(value[:5],s)
    if s<0:
        value[5:10] *= AXES
    return value


def predict(f,packets,skill):
    optical = servo.wide.vision.glimpse(f,packets)
    return np.array(f) if optical is None else skill.eye.predict(optical)


class Stroke:
    """One optical read through the fifth packet and a smooth direct approach."""
    def __init__(self,banks,prior,ready,forecast,previous,*,support=True):
        self.ready = ready
        self.bank = banks[int(ready.front)]
        self.prior = prior
        self.f = np.asarray(forecast)
        self.guard = (servo.wide.support.Floor(prior.body,self.ready.limits,np.asarray(previous)[:5])
                      if support else None)
        self.packets = []

    def step(self,packet,q,ref):
        k = len(self.packets)
        if k>=46:
            return np.zeros(5)
        self.packets.append(packet)
        q,ref = np.array(q[:5]),np.array(ref[:5])
        if k<STEP:
            if self.guard is not None:
                self.guard.base.previous = q.copy()
            return self.ready.issue(ref)
        if k==STEP:
            self.arrival = predict(self.f,self.packets,self.prior)
            f,pose,side = target(self.arrival,ref,self.ready.front)
            self.code = restore(self.bank.read(f,pose),side)
            self.tape = servo.rates(self.code,self.arrival,ref,self.ready.last,self.ready.limits)
        v = self.tape[k-STEP]
        return self.guard.issue(q,ref,v) if self.guard is not None else v


def load(files,version="first"):
    files.update({Path(__file__),Path(servo.__file__),Path(servo.wide.__file__)})
    early = forecast.load(files)
    path = ROOT/f"{version}.npz"
    files.add(path)
    with np.load(path) as bank:
        prep = Prepare(*(bank[k] for k in ("keys","advantage","pose","score")))
        motor = [Bank(*(bank[k+t] for k in ("x","z","c"))) for t in ("0","1")]
    return early,prep,motor
