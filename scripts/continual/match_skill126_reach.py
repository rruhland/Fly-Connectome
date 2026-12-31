"""Continuous rear and forward joint rates from the public cue and its revision."""
from pathlib import Path
import numpy as np
from . import match_skill126 as prior

K = prior.K
BANK = prior.MODEL.with_name("reach.npz")


def load(files):
    files.update([Path(__file__),Path(prior.__file__),BANK])
    with np.load(BANK) as a:
        return tuple(prior.Bank(a["k"+i],a["v"+i],a["c"+i],a["lag"]) for i in ("0","1"))


def rates(code, f, k, ref, last, limits, lag):
    step, lo, hi = limits
    v = code[5:10]
    target = code[:5]-lag[0]-lag[1]*v
    length = np.clip(f[2]*60.+code[10]-k,8.,44.-k)
    start = np.asarray(last)*step
    transit = (target-ref-2.55*v-start)/(length-3.55)
    t = np.arange(47-k)
    ramp = prior.movement.response.ramp
    begin = ramp(t,2.)
    strike = ramp(t-length+4.3,3.5)
    end = ramp(t-length-.9,3.)
    path = ref + (t-begin)[:,None]*start + (begin-strike)[:,None]*transit + (strike-end)[:,None]*v
    return np.clip(np.diff(np.clip(path,lo,hi),axis=0)/step,-.8,.8)


class Drive:
    def __init__(self, banks, model, limits, forecast, previous, last, *, early):
        self.banks, self.model = banks, model
        self.guard = prior.movement.support.Floor(model.body,limits,previous)
        self.limits = limits
        self.f = np.array(forecast)
        self.q = np.array(previous)
        self.last = np.array(last)
        self.early = early
        self.frames, self.reads = [], []

    def read(self, k, q, ref):
        cue = prior.movement.vision.glimpse(self.f,self.frames) if k else None
        f = self.f if cue is None else self.model.eye.predict(cue)
        address, side = prior.key(f,q,self.q,ref,self.last)
        address[2] += (K-k)/60.
        # Fast readouts of motor experience. Favor the forward motion only
        # when this side of the table is already near the measured arm.
        options = []
        for i,bank in enumerate(self.banks):
            code,stats = bank.read(address,side)
            burden = np.log1p(stats["cost"]) + .20*stats["distance"] + .17*stats["weight"]
            if i and (address[6]<-.15 or address[8]<-1.25):
                burden += 100.
            options.append(dict(code=code,burden=burden,**stats))
        index = int(options[1]["burden"] < options[0]["burden"])
        selected = options[index]
        self.reads.append(dict(k=k,f=f,address=address,options=options,index=index))
        self.tape = rates(selected["code"],f,k,ref,self.last,self.limits,self.banks[index].lag)
        self.at = k

    def step(self, packet, q, ref, old):
        k = len(self.frames)
        if k >= 46:
            return old
        self.frames.append(packet)
        q,ref = np.array(q[:5]),np.array(ref[:5])
        if not self.early and k<K:
            u = np.array(old[:5])
            self.guard.base.previous = q.copy()
        else:
            if k in (0,K):
                self.read(k,q,ref)
            u = self.guard.issue(q,ref,self.tape[k-self.at])
        self.q,self.last = q,u
        return u
