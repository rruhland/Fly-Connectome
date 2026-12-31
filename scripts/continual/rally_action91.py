"""Two direct reads of an acquired joint movement, one before tracking has settled."""
from dataclasses import dataclass
import numpy as np

from . import rally_shift82 as response
from . import rival_glide59 as support, rival_retarget66 as vision

K = vision.K
# Orientation about which the optical fit reflects, independent of the arrival.
ZERO = -.7367
WIDTH = np.array([.067,.045,.077,.49,.69,.77,.24,.31,.47,.37,.21])


def reflect(q, side):
    return (np.asarray(q)-[0.,0.,0.,0.,ZERO])*[side,1.,1.,1.,side]+[0.,0.,0.,0.,ZERO]


def address(f, q, dq, front):
    side = 1. if f[0] >= 0 else -1.
    if front:
        side = 1. if q[0] >= 0 else -1.
    keys = np.asarray(f)*[side,1.,1.,side,1.,1.]
    # Approximate the free drift with greater inertia on proximal pitch axes.
    arm = reflect(q + np.array([.22,1.4,.85,.3,.20])*dq, side)
    return np.r_[keys, arm], side


@dataclass
class Map:
    keys: np.ndarray
    values: np.ndarray
    cost: np.ndarray

    def read(self, x, side):
        a = (self.keys-x)/WIDTH
        d = np.sum(a*a,axis=1)
        i = np.argpartition(d,119)[:120]
        a = np.column_stack([np.ones(len(i)),a[i]])
        w = np.exp(-2.35*(d[i]-min(d[i]))/max(.60, np.median(d[i])))/(1.+self.cost[i]/14.)
        reg = np.diag([0.]+[.042]*6+[.20]*5)
        h = np.linalg.solve(a.T@(a*w[:,None])+reg, np.eye(12)[0])
        coef = w*(a@h)
        z = (coef/coef.sum())@self.values[i]
        z[:5] = reflect(z[:5],side)
        z[5:10] *= [side,1.,1.,1.,side]
        return z


def rates(z, f, k, ref, last, limits, lag):
    step, lo, hi = limits
    # Inverse reads are expressed relative to the four-read CL2082 origin.
    target = z.copy()
    target[10] += K-k
    target = lag.adjust(target, f, ref)
    length = np.clip(f[2]*60.+z[10]-k,8.,44.-k)
    speed = target[5:10]
    initial = np.asarray(last)*step
    # Match the existing rate over 2 ticks, then a shorter bend into delivery.
    t = np.arange(47-k)
    end = response.ramp(t-length+5.,4.)
    begin = response.ramp(t,2.)
    u = (target[:5]-ref-3.*speed-initial)/(length-4.)
    curve = (ref + (t-begin)[:,None]*initial + (begin-end)[:,None]*u
             + (end-response.ramp(t-length-1.,4.))[:,None]*speed)
    return np.clip(np.diff(np.clip(curve,lo,hi),axis=0)/step,-.8,.8)


class Stroke:
    """A cue starts the movement. Observations after the second read cannot revise it."""
    def __init__(self, bank, eye, lag, body, limits, forecast, prev_q, last, *, late=False):
        self.bank, self.eye, self.lag = bank, eye, lag
        self.f, self.limits = np.array(forecast), np.asarray(limits)[:,:5]
        self.prev, self.last = np.array(prev_q)[:5], np.array(last)[:5]
        self.guard = support.Floor(body, self.limits, self.prev)
        self.frames, self.reads = [], []
        self.late = late

    def step(self, x, q, ref, original=None):
        k = len(self.frames)
        if k >= 46:
            return np.zeros(5)
        self.frames.append(x)
        q, ref = np.array(q[:5]), np.array(ref[:5])
        if k==0:
            # Distinguish the two continuous sleeves from where the arm started.
            self.front = abs(q[0])>.39 and q[2]>-.82
        if k==K or (k==0 and not self.late):
            key = vision.glimpse(self.f,self.frames) if k else None
            f = self.f if key is None else self.eye.predict(key)
            a, side = address(f, q, q-self.prev, self.front)
            a[2] -= k/60.
            z = self.bank[int(self.front)].read(a, side)
            self.reads.append((k,a,side,z))
            self.tape = rates(z, f, k, ref, self.last, self.limits, self.lag)
            self.at = k
        if self.late and k<K:
            u = np.asarray(original)[:5]
            self.guard.base.previous = q.copy()
        else:
            u = self.guard.issue(q, ref, self.tape[k-self.at])
        self.prev, self.last = q, u
        return u
