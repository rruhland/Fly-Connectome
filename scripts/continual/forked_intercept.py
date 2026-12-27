"""CL1912. Choose a practiced continuation on an inward assisted reading."""
import numpy as np


def side(x):
    if x is None or x[4] >= -.85:
        return 0
    return 1 if x[0]+.5*x[3] >= 0 else -1


class Choice:
    """Two recorded movements and a shared prefix. No simulator or teacher."""
    def __init__(self, rates, positive, ref, limits, weight=.5, delay=0, reverse=False):
        self.rates = np.asarray(rates)
        assert self.rates.shape[0] == 2 and np.max(abs(self.rates)) <= .8
        self.w = weight
        self.positive = positive
        self.delay = delay
        self.reverse = reverse
        self.step, self.lo, self.hi = limits
        self.targets = np.stack((ref, ref))
        self.read = self.branch = None
        self.k = 0

    def command(self, x, ref):
        if self.branch is None and (direction := side(x)):
            self.read = self.k
            self.branch = int((direction == 1) != self.positive) ^ int(self.reverse)
        u = self.rates[:, self.k]
        self.targets = np.clip(self.targets+self.step*u, self.lo, self.hi)
        self.k += 1
        if self.branch is None or self.k <= self.read+self.delay:
            return self.w*u[0]+(1.-self.w)*u[1]
        return np.clip((self.targets[self.branch]-ref)/self.step, -.8, .8)


def rollout(agent, track, ref, limits):
    step, lo, hi = limits
    actions = []
    for x in track:
        u = agent.command(x, ref)
        actions.append(u)
        ref = np.clip(ref+step*u, lo, hi)
        if agent.k == agent.rates.shape[1]:
            break
    if agent.branch is None:
        raise ValueError('no inward observation')
    while agent.k < agent.rates.shape[1]:
        u = agent.command(None, ref)
        actions.append(u)
        ref = np.clip(ref+step*u, lo, hi)
    return np.stack(actions)
