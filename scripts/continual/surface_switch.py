"""CL264. Infer whether the learned change still applies from past optical errors."""
import numpy as np
from . import surface_memory as policy


class Memory:
    def __init__(self,forget=False):
        self.changed = policy.Memory()
        self.forget = forget
        self.prob = .1
        self.n = 0

    def read(self):
        if self.prob>.5:
            return self.changed.read()
        return np.zeros(2),False

    def write(self,design,error):
        x = design[policy.INDEX]/policy.SCALE[:,None]
        y = error[policy.INDEX]/policy.SCALE
        theta,_ = self.changed.read()
        cov = np.eye(4)+x@np.linalg.solve(self.changed.precision,x.T)
        residual = y-x@theta
        ll = .5*(y@y-residual@np.linalg.solve(cov,residual)-np.linalg.slogdet(cov)[1])
        p = .1+.8*self.prob if self.n else .1
        odds = np.log(p/(1.-p))+ll
        self.prob = float(1./(1.+np.exp(-np.clip(odds,-50.,50.))))
        if self.prob>.5:
            self.changed.write(design,error)
        elif self.forget:
            self.changed = policy.Memory()
        self.n += 1
