"""A public joint-rate readout shared between a settled and a withdrawing arm."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from . import rally_action91 as movement

K = movement.K
MODEL = Path("artifacts/cl2126_match_skill/timed.npz")
WIDTH = np.array([.052,.041,.061,.45,.56,.60, .25,.36,.45,.35,.24, .40,.38,.48,.37,.27])


def key(f, q, prev, ref, last):
    side = -1. if f[0] < 0. else 1.
    x = np.asarray(f)*[side, 1., 1., side, 1., 1.]
    x[2] -= K/60.
    q = np.asarray(q)
    initial = q + (q - prev)*[.6, 1.5, .9, .45, .35]
    request = np.asarray(ref) + np.asarray(last)*5.2/60.
    return np.r_[x, movement.reflect(initial,side),movement.reflect(request,side)], side


@dataclass(frozen=True)
class Bank:
    keys: np.ndarray
    values: np.ndarray
    costs: np.ndarray
    lag: np.ndarray

    def read(self, address, side):
        # One regularized local linear regression, with lower weight on costly fits.
        x = (self.keys-address)/WIDTH
        d = np.sum(x*x, axis=1)
        neighbors = np.argpartition(d,127)[:128]
        near = neighbors[np.argsort(d[neighbors])]
        a = np.column_stack((np.ones(len(near)), x[near]))
        w = np.exp(-2.7*(d[near]-d[near[0]])/max(.55,d[near[63]]))/(1.+self.costs[near]/17.)
        h = np.linalg.solve(a.T@(a*w[:,None])+np.diag([0.]+[.026]*6+[.18]*5+[.28]*5), np.eye(17)[0])
        z = ((a@h)*w)@self.values[near]
        z[:5] = movement.reflect(z[:5],side)
        z[5:10] *= [side,1.,1.,1.,side]
        info = dict(distance=d[near[0]], cost=np.median(self.costs[near[:20]]),weight=np.sum(abs((a@h)*w)))
        return z,info


def load(files, name="timed"):
    files.update([Path(__file__),MODEL,Path(movement.__file__)])
    if name not in ("timed","center"):
        raise ValueError(name)
    with np.load(MODEL) as data:
        return Bank(data["keys"],data["v"+name],data["c"+name],data["lag"])


def rates(code, f, ref, last, lag, limits):
    """Integrate linear transitions in rate, with a plateau across the contact window."""
    step, lo, hi = limits
    speed = code[5:10]
    target = code[:5]-lag[0]-lag[1]*speed
    length = np.clip(f[2]*60.+code[10]-K,8.,38.)
    start = np.asarray(last)*step
    transit = (target-ref-3.5*speed-start)/(length-4.5)
    t = np.arange(47-K)
    ramp = movement.response.ramp
    begin = ramp(t,2.)
    strike = ramp(t-length+5.5,4.)
    end = ramp(t-length-1.,3.)
    curve = ref + (t-begin)[:,None]*start + (begin-strike)[:,None]*transit + (strike-end)[:,None]*speed
    return np.clip(np.diff(np.clip(curve,lo,hi),axis=0)/step,-.8,.8)


class Stroke:
    def __init__(self, model, prior, limits, forecast, previous, last):
        self.model = model
        self.eye = prior.eye
        self.guard = movement.support.Floor(prior.body,limits,previous)
        self.limits = limits
        self.f = np.array(forecast)
        self.q = np.array(previous)
        self.last = np.array(last)
        self.frames = []
        self.info = {}

    def step(self, packet, q, ref, old):
        k = len(self.frames)
        if k >= 46:
            return old
        self.frames.append(packet)
        q,ref = np.array(q[:5]),np.array(ref[:5])
        if k < K:
            u = np.array(old[:5])
            self.guard.base.previous = q.copy()
        else:
            if k == K:
                optical = movement.vision.glimpse(self.f,self.frames)
                f = self.f if optical is None else self.eye.predict(optical)
                address,side = key(f,q,self.q,ref,self.last)
                code,info = self.model.read(address,side)
                self.tape = rates(code,f,ref,self.last,self.model.lag,self.limits)
                self.info.update(f=f,code=code,address=address,**info)
            u = self.guard.issue(q,ref,self.tape[k-K])
        self.q,self.last = q,u
        return u
