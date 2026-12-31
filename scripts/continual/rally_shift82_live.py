"""CL2082. Direct public readout of the measured-state practice bank."""
from copy import deepcopy

import numpy as np

from . import rally_shift82 as motor

SCALE = np.r_[motor.SCALE, [.59, .34, .44, .39, .49]]


def address(f, q, previous):
    return np.r_[f, q+1.5*(q-previous)]


class Memory:
    def __init__(self, keys, codes, costs, inverse, writes):
        self.keys = np.asarray(keys)/SCALE
        self.codes, self.costs = np.asarray(codes), np.asarray(costs)
        self.inverse = deepcopy(inverse)
        self.writes = writes

    def read(self, state):
        # A kernel regression in the neighborhood of the most supported posture.
        delta = self.keys-state/SCALE
        d = np.sum(delta*delta, axis=1)
        near = np.argpartition(d, 95)[:96]
        a = delta[near]
        y = self.codes[near]
        r = d[near]+.22*np.log1p(self.costs[near])
        chosen = r.argmin()
        radius = max(.48, np.median(d[near]))
        difference = np.sum((y[:, :5]-y[chosen, :5])**2, axis=1)
        weights = np.exp(-2.5*(r-r[chosen])/radius-2.8*difference)
        basis = np.column_stack((np.ones(len(a)), a))
        ridge = np.diag([0.]+[.09]*6+[.64]*5)
        gram = basis.T@(weights[:, None]*basis)+ridge
        coeff = weights*(basis@np.linalg.solve(gram, np.eye(len(gram))[0]))
        return (coeff/coeff.sum())@y

    def action(self, f, q, previous, ref, limits):
        code = self.read(address(f, q, previous))
        rates = motor.decode(code, f, ref, limits, self.inverse)
        return rates, code

    def observe(self, q, ref):
        if self.writes:
            return self.inverse.update(q, ref)
        return 0
