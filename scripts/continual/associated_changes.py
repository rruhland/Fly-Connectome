"""CL296. Compare a learned transition rate to associations with the current body."""
import numpy as np
from . import drive_surface as readout,drive_observer as sensor

ROLES = ('online','wins','faults','temporal','paired','previous','drive','table','linked','cold','frozen')


def optical(f,d,label):
    table = readout.table
    options = np.stack([f,f+d@readout.ADJUSTMENT])
    cost = ((options-label)[:,table.INDEX]/table.SCALE)**2
    return int(cost.sum(1).argmin())


def drive(models,q,ref,commands,limits):
    costs = sensor.errors(models,q,ref,commands,limits)
    return costs.argmin(1)//2


class Memory:
    def __init__(self,role):
        assert role in ROLES
        self.role = role
        self.last = None
        self.count = np.ones((2,2))
        self.transition = np.ones(2)
        self.weight = np.full(2,.5)

    def early(self):
        if self.last is None or self.role in ('drive','linked','frozen'):
            return 0
        return self.last

    def probabilities(self,body):
        given = self.count[body]
        p = .5 if self.last is None else self.transition[self.last]/self.transition.sum()
        return np.array([p,given[1]/given.sum()])

    def late(self,body):
        if self.role=='frozen':
            return 0
        if self.role=='drive':
            return 2*body
        if self.role=='linked':
            return 3*body
        probabilities = self.probabilities(body)
        p = {'paired':probabilities[1],'temporal':probabilities[0]}.get(self.role,self.weight@probabilities)
        keep = self.role=='previous' or abs(p-.5)<1.e-12
        surface = self.early() if keep else int(p>.5)
        return surface+(0 if self.role=='table' else 2*body)

    def write(self,body,surface,won):
        if (self.role in ('drive','linked','frozen') or
            self.role=='wins' and not won or self.role=='faults' and won):
            return
        p = self.probabilities(body)
        self.weight *= p if surface else 1.-p
        self.weight /= self.weight.sum()
        self.count[body,surface] += 1.
        if self.last is not None:
            self.transition[int(self.last==surface)] += 1.
        self.last = surface
