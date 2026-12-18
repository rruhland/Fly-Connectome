"""CL563. Cross-joint and local responses to recent issued commands, in counts."""
from pathlib import Path
import numpy as np
from . import phase_memory

ROOT = Path('artifacts/cl563_exchange_lag')
UNIT = phase_memory.UNIT


class Response:
    def __init__(self,coeff):
        self.coeff = np.asarray(coeff)[:,::2]
        self.history = np.zeros((5,2))
        # The first three lag weights apply across axes. Deviations specific
        # to individual axes have four times the shrinkage penalty.
        self.gram = np.diag([16.]*3+[64.]*15)
        self.rhs = np.zeros(18)
        self.pending = None
        self.weights = np.zeros(18)

    def predict(self,change):
        x = np.column_stack((change,self.history))
        design = np.zeros((5,18))
        design[:,:3] = x
        design[:,3:].reshape(5,5,3)[np.arange(5),np.arange(5)] = x
        mean = (x*self.coeff).sum(axis=1)
        return mean,design,design@self.weights

    def issue(self,change):
        if self.pending is not None:
            raise ValueError('Missing feedback')
        mean,design,delta = self.predict(change)
        self.pending = mean,design
        self.history[:,1] = self.history[:,0]
        self.history[:,0] = change
        return mean+delta

    def observe(self,error):
        if self.pending is None:
            raise ValueError('No issued command')
        mean,design = self.pending
        self.gram += design.T@design
        self.rhs += design.T@(error-mean)
        self.weights = np.linalg.solve(self.gram,self.rhs)
        self.pending = None
