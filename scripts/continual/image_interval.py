"""CL1212. Predict visible intervals one rise at a time, in held radius units."""
from dataclasses import dataclass
from statistics import median

import numpy as np

from .return_spot import Drop,History


@dataclass
class Fit:
    gram: np.ndarray
    target: np.ndarray

    @classmethod
    def new(cls,prior=None):
        return cls(np.eye(7),np.zeros(7) if prior is None else prior.copy())

    def weights(self):
        return np.linalg.solve(self.gram,self.target)

    def learn(self,x,interval):
        self.target += x*(interval-250.)
        self.gram += np.outer(x,x)


def observe(marks):
    """Forecast input sealed on first reversal, label released on the next."""
    low = Drop(History())
    out = {}
    previous = []
    for m in marks:
        low.observe(m.read,m.frame,m.gap,m.dx)
        if m.read<0 or m.gap is None or m.dx is None:
            continue
        previous.append(m)
        info = low.result
        if 'first_ms' in info and not out:
            a,b,c = previous[-3:]
            left,right = b.frame-a.frame,c.frame-b.frame
            down,rise = (a.gap-b.gap)/left,(c.gap-b.gap)/right
            x = [1.,(previous[0].gap-10.)/5.,b.gap-2.,(down-.06)/.06,
                 (rise-.04)/.04,(left-33.)/33.,(right-33.)/33.]
            # Constant acceleration in a camera where 1 radius equals 20 mm.
            out.update(at=c.read,first=b.frame,x=x,ballistic=right+2*rise*20000/9.81)
        if 'second_ms' in info:
            out.update(interval=info['second_ms']-out['first'],learned=m.read)
            break
    return out


def prior(streams):
    fit = Fit.new()
    for stream in streams:
        for row in stream:
            if 'interval' in row:
                fit.learn(np.array(row['x']),row['interval'])
    return fit.weights()


def replay(stream,weights):
    transfer,cold = Fit.new(weights),Fit.new()
    observed,errors = [],[]
    for original in stream:
        row = dict(original,n=len(observed))
        if 'x' in row:
            x = np.array(row['x'])
            frozen = 250.+float(x@weights)
            row['pred'] = dict(online=250.+float(x@transfer.weights()),cold=250.+float(x@cold.weights()),
                               offset=frozen+sum(errors)/(1+len(errors)),frozen=frozen,
                               median=median(observed) if observed else 250.,ballistic=row['ballistic'])
            if 'interval' in row:
                target = row['interval']
                observed.append(target)
                errors.append(target-frozen)
                for fit in (transfer,cold):
                    fit.learn(x,target)
        yield row
