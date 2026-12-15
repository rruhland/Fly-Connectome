"""CL297. Track a changing association between body response and ball flight."""
import numpy as np
from . import associated_changes as old

ROLES = ('share','locked','time','online','paired','previous','frozen','drive','success','error','simple')


class Filter:
    def __init__(self,role):
        self.role = role
        self.last = None
        self.n = 3 if role=='time' else 5
        self.weight = np.full(self.n,1./self.n)

    def predictions(self,body):
        if self.last is None:
            t = [.5,.5,.5]
        elif self.last:
            t = [.15,.50,.85]
        else:
            t = [.85,.50,.15]
        if self.n==3:
            return np.array(t)
        response = .5 if body is None else (.9 if body else .1)
        return np.array([*t,response,1.-response])

    def early(self):
        return int(self.weight@self.predictions(None)>.5+1.e-12)

    def late(self,body):
        return 2*body+int(self.weight@self.predictions(body)>.5+1.e-12)

    def write(self,body,surface,won):
        if self.role=='success' and not won or self.role=='error' and won:
            return
        likelihood = self.predictions(body)
        self.weight *= likelihood if surface else 1.-likelihood
        self.weight /= self.weight.sum()
        if self.role!='locked':
            self.weight = .9*self.weight+.1/self.n
        self.last = surface


def new(role):
    assert role in ROLES
    return old.Memory(role) if role in old.ROLES else Filter(role)
