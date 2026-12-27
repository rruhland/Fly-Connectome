"""CL1717. Store a complete nonlinear predictor with each discovered response."""
from copy import deepcopy
from pathlib import Path
from time import process_time_ns

import numpy as np

from . import predictive_switch as gate,servo_state as servo

ROOT = Path('artifacts/cl1717_nonlinear_recall')
LOCK = '6c44b9330263112b50f01ab91083bf2fa691d5f364a3b91d0cbd6ef26d8c4952'


def initial(prior):
    return np.r_[prior['mean'],np.ravel(prior['P'])]


def run(actor,du,q,writes=None):
    """Normalize both tasks to degrees relative to the start of a movement."""
    start = process_time_ns()
    actor.reset()
    setup = process_time_ns()
    u = np.zeros(3)
    forecasts,baseline,ms = [],[],[]
    for i,d in enumerate(du):
        t = process_time_ns()
        u = u+d if writes is None else writes[i]
        now = q[i]-q[0]
        pred = actor.tick(u,now)
        forecasts.append(pred['adaptive'])
        if 'routed_linear' in pred:
            baseline.append(pred['routed_linear'])
        ms.append((process_time_ns()-t)/1.e6)
    t = process_time_ns()
    # The last read closes the last real write. No new prediction is scored
    # or carried across the boundary. The next movement clears transient state.
    actor.tick(u,q[-1]-q[0])
    info = actor.finish() if isinstance(actor,Bank) else {}
    end = process_time_ns()
    target = np.diff(q,axis=0)
    def errors(x):
        return (np.mean(abs(x-target),axis=1)/gate.STEP).tolist()
    if baseline:
        info['linear'] = errors(np.array(baseline))
    return dict(err=errors(np.array(forecasts)),setup=(setup-start)/1e6,
                ms=ms,tail=(end-t)/1e6,total=(end-start)/1e6,**info)


class Bank:
    def __init__(self,prior):
        self.prior = prior
        self.states = {}
        self.fresh = 0
        self.mask = False

    def reset(self):
        keys = list(self.states)
        if self.mask:
            keys = keys[-1:]
        self.keys = keys+[self.fresh]
        p = np.ones(len(self.keys))
        if keys:
            p *= .1/len(keys)
            p[-2] = .9
        linear = [self.states[k][0] for k in keys]+[initial(self.prior)]
        self.route = gate.Scratch(linear,p)
        self.models = [deepcopy(self.states[k][1]) for k in keys]+[servo.Body(self.prior)]
        for m in self.models:
            m.reset()
        self.u = np.zeros(3)
        self.q = None

    def tick(self,u,q):
        if self.q is not None:
            self.route.observe(q-self.q)
        p = gate.weights(self.route.logs)
        linear = self.route.predict(u-self.u)
        choices = np.stack([m.tick(u,q)['adaptive'] for m in self.models])
        self.u,self.q = u.copy(),q.copy()
        return dict(adaptive=p@choices,routed_linear=linear)

    def finish(self):
        j = int(np.argmax(self.route.logs))
        key = self.keys[j]
        if not self.mask:
            self.states.pop(key,None)
            if key==self.fresh:
                self.fresh += 1
            self.states[key] = self.route.state(j),self.models[j]
            if len(self.states)>gate.MAX:
                del self.states[next(iter(self.states))]
        return dict(keys=self.keys,selected=key,weights=gate.weights(self.route.logs).tolist())
