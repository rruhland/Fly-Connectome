"""CL1968. Public error and body feedback change continuous direct rates."""
from dataclasses import dataclass

import numpy as np
from . import field_rates as rates

TICK = 2*np.pi/4096
WINDOW = 20
TARGET = .075


def response(ref, q):
    """Three pitch responses in four lag bins from completed reference intervals."""
    du, dq = np.diff(ref,axis=1), np.diff(q,axis=1)
    n, t, axes = du.shape
    time = np.arange(t)
    lag = time[:,None]-time[None,:]
    bins = np.array([((lag>=lo)&(lag<hi)).astype(float) for lo,hi in
                     ((0,2),(2,4),(4,6),(6,9))])
    x = np.einsum("hij,njk->nkih",bins,du)
    xt = x.swapaxes(-2,-1)
    a = xt@x + 12.*np.eye(4)
    b = xt@dq.transpose(0,2,1)[...,None]
    return np.linalg.solve(a,b)[...,0]


def encode(ref,q,height,speed,*,normalized=False):
    """Tensors of pre-write counts and causal optical samples since activation.

    A short or interrupted sequence is excluded by the caller. The local
    trough and following crest are measured only on the finished exchange.
    """
    n = len(height)
    if height.shape!=(n,WINDOW) or speed.shape!=height.shape or ref.shape!=q.shape or ref.shape!=(n,WINDOW,3):
        raise ValueError("Expected one window of observations per offer")
    t = np.arange(WINDOW)
    lane = np.arange(n)
    low = height[:,:7].argmin(axis=1)
    up = (t>low[:,None]) & (t<=low[:,None]+7)
    crest = np.where(up,height,-np.inf).argmax(axis=1)
    peak = height[lane,crest]
    rise = peak - height[lane,low]
    down = (t>crest[:,None]) & (t<=crest[:,None]+5)
    seen = ((np.where(up,speed,-np.inf).max(axis=1)>.15) &
            (np.where(down,speed,np.inf).min(axis=1)<-.08) &
            (rise>.008) & (rise<.20))
    impulse = response(ref[:,:15],q[:,:15])
    # Early less late lag coefficients form a continuous timing contrast.
    lag = impulse@np.array([2.,1.,-1.,-.5])
    arm = (lag[:,0]-.22)/.40
    tip = (lag[:,2]-.42)/.27
    error = (rise-TARGET)/.028
    if normalized:
        # The secant has its effective midpoint near half a nominal read.
        arrival = height[:,0] + (speed[:,0]-.1635)**2/19.62 - .026
        error = (peak-.026-.44*arrival.clip(.14,.27))/.025
    z = np.stack([error,arm,tip],axis=1)
    return z.clip(-1.6,1.6), seen, rise, impulse


def features(z):
    e,arm,tip = np.moveaxis(z,-1,0)
    lag = .7*arm+.3*tip
    return np.stack([np.ones_like(e),e,lag,e*lag],axis=-1)


def modify(prior, weights, state):
    """A continuous change of feedback gains, including current camera velocity."""
    x = features(state)
    a = weights.reshape(-1,x.shape[-1],rates.DIM)
    return prior + np.einsum("nk,nkd->nd",x,a)


@dataclass(frozen=True)
class Feedback:
    """Measured information from a completed trial, in public units."""
    error: tuple
    rise: float
    impulse: tuple
    samples: int


class Trace:
    """One read and the actual following receipt. Never assume a write succeeded."""
    def __init__(self,normalized=False):
        self.normalized = normalized
        self.q,self.ref,self.height,self.velocity,self.stamps = [],[],[],[],[]
        self.start_q = self.start_ref = self.expected = self.when = None
        self.valid = True

    def observe(self,obs,request,receipt):
        q,ref,u = (np.asarray(v,dtype=float) for v in (obs.q,obs.ref,receipt.issued))
        good = (obs.valid and receipt.valid and receipt.ack is not None and
                obs.time<=receipt.ack<=obs.time+.050 and
                not (obs.hold or obs.resumed or receipt.hold or receipt.resumed) and
                all(x.shape==(5,) and np.isfinite(x).all() for x in (q,ref,u)))
        if good and self.expected is not None:
            good = (np.max(abs(self.expected-ref))<=.51*TICK and
                    .016-1e-8<=obs.time-self.when<=.055+1e-8)
        if request.ended and request.reason in ("feedback interrupted","outside simulated practice"):
            good = False
        self.valid &= bool(good)
        if not self.valid:
            return
        if self.start_q is None:
            self.start_q,self.start_ref = q.copy(),ref.copy()
        self.expected,self.when = u.copy(),obs.time
        if request.enabled and len(self.q)<WINDOW:
            cue = request.cue
            if (cue is None or not np.isfinite((cue.stamp,cue.height,cue.speed)).all()
                    or self.stamps and cue.stamp<self.stamps[-1] or cue.stamp>obs.time):
                self.valid = False
                return
            self.q.append(np.rint((q-self.start_q)[1:4]/TICK))
            self.ref.append(np.rint((ref-self.start_ref)[1:4]/TICK))
            self.height.append(cue.height)
            self.velocity.append(cue.speed)
            self.stamps.append(cue.stamp)

    def finish(self):
        if not self.valid or len(self.q)<WINDOW or len(set(self.stamps))<9:
            return None
        z,seen,rise,impulse = encode(*(np.array([x]) for x in
                                      (self.ref,self.q,self.height,self.velocity)),normalized=self.normalized)
        if not seen[0]:
            return None
        return Feedback(tuple(z[0].tolist()),float(rise[0]),
                        tuple(map(tuple,impulse[0].tolist())),len(set(self.stamps)))


class Memory:
    """Learn between attempts by a continuous update from signed error."""
    MODES = ("carry","body","optics","wrong","first","last","reset","zero","fixed","flip_height","flip_lag")
    def __init__(self,prior,change,mode="carry"):
        self.prior = np.asarray(prior,dtype=float).copy()
        self.change = np.asarray(change,dtype=float).copy()
        if (self.prior.shape!=(rates.DIM,) or self.change.shape!=(4*rates.DIM,) or
                not np.isfinite(self.change).all() or not np.isfinite(self.prior).all() or
                mode not in self.MODES):
            raise ValueError("Invalid learned motion")
        self.mode = mode
        self.state = np.zeros(3)
        self.count = 0

    def weights(self):
        if not self.count and self.mode!="fixed":
            return self.prior.copy()
        return modify(self.prior,self.change,self.state[None])[0]

    def update(self,previous):
        if (previous is None or self.mode in ("reset","fixed") or
                self.mode=="first" and self.count):
            return
        value = np.array(previous.error,dtype=float)
        if value.shape!=(3,) or not np.isfinite(value).all() or np.max(abs(value))>1.6:
            raise ValueError("Invalid feedback")
        if self.mode=="wrong":
            value *= -1.
        if self.mode=="flip_height":
            value[0] *= -1.
        if self.mode=="flip_lag":
            value[1:] *= -1.
        if self.mode in ("zero","body"):
            value[0] = 0.
        if self.mode in ("zero","optics"):
            value[1:] = 0.
        amount = 1. if not self.count or self.mode=="last" else .60
        self.state += amount*(value-self.state)
        self.count += 1

    def save(self):
        return dict(mode=self.mode,count=self.count,state=self.state.tolist(),version=1)

    def restore(self,checkpoint):
        state = np.array(checkpoint["state"],dtype=float)
        n = checkpoint["count"]
        if (checkpoint.get("mode")!=self.mode or checkpoint.get("version")!=1
                or type(n) is not int or n<0 or state.shape!=(3,)
                or not np.isfinite(state).all() or np.max(abs(state))>1.601):
            raise ValueError("Invalid checkpoint")
        self.state,self.count = state,n
