"""CL496. Share an estimate of the persistence of velocity changes between tasks."""
import numpy as np
from .impact_readout import flight

DT = 1./30
MODES = ('online','frozen','cold','raw','half','previous')


class Trust:
    def __init__(self):
        self.gram = 2.*np.eye(5)
        self.cross = np.zeros(5)
        self.n = 0

    def read(self, features):
        return np.clip(.5+features@np.linalg.solve(self.gram,self.cross),0.,1.)

    def write(self, features, old, new, observed):
        # Softly bound each component's leverage, even on a reversal.
        d = new-old
        scale = np.hypot(.1,d)
        z = features*(d/scale)[:,None]
        y = np.clip((observed-.5*(new+old))/scale,-2.,2.)
        self.gram += z.T@z
        self.cross += z.T@y
        self.n += 1


def basis(a,b,c):
    v = flight(b[3:],DT)
    d = c[3:]-v
    prev = np.zeros(3) if a is None else b[3:]-flight(a[3:],DT)
    movement = (c[:3]-b[:3])/DT-.5*(v+b[3:])
    def agree(x):
        return 2*x*d/(x*x+d*d+.02**2)
    return np.column_stack((np.ones(3),np.abs(d)/np.hypot(d,.1),agree(prev),agree(movement),
                            np.full(3,np.linalg.norm(d)/np.hypot(np.linalg.norm(d),.3)))), v


class Stream:
    def __init__(self, memory, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.model = memory
        self.mode = mode
        self.clear()

    def clear(self):
        self.a = self.b = self.prediction = self.pending = None

    def observe(self, x):
        if x is None:
            self.clear()
            return None,None
        x = np.asarray(x,float)
        if x.shape!=(6,) or not np.isfinite(x).all():
            raise ValueError('Invalid ball observation')
        error = None
        if self.pending is not None:
            error = np.abs(self.prediction-x[3:])
            if self.mode in ('online','cold'):
                self.model.write(*self.pending,x[3:])
        result = x.copy()
        self.weight = np.ones(3)
        if self.b is not None:
            features,v = basis(self.a,self.b,x)
            old,new = flight(v,DT),flight(x[3:],DT)
            value = {'raw':1.,'half':.5,'previous':0.}.get(self.mode)
            self.weight = self.model.read(features) if value is None else np.full(3,value)
            self.prediction = old+self.weight*(new-old)
            self.pending = (features,old,new)
            delta = (1.-self.weight)*(v-x[3:])
            result[:3] += delta*DT
            result[3:] += delta
        self.a,self.b = self.b,x.copy()
        return result,error
