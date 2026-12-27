"""CL1711. Predictive routing without task or installation labels."""
from pathlib import Path

import numpy as np

from . import interleaved_pitch as source

ROOT = Path('artifacts/cl1711_predictive_switch')
LOCK = '99595d46b4d572d31b8bb234593dc8fd6471e86f3df2b17aede1151c4bdf19fa'
STEP = source.STEP
WIDTH = 24
MAX = 8


def weights(logs):
    a = np.exp(logs-np.max(logs))
    return a/a.sum()


class Scratch:
    """Cloned candidates. Read a prediction before supplying the next measurement."""

    def __init__(self, states, probabilities, gaussian=False):
        states = np.stack(states)
        self.w = states[:,:WIDTH].copy()
        self.p = states[:,WIDTH:].reshape(-1,WIDTH,WIDTH).copy()
        self.logs = np.log(probabilities)
        self.gaussian = gaussian
        self.x = np.zeros((3,WIDTH))
        self.pending = None

    def predict(self, du):
        if self.pending is not None:
            raise RuntimeError('Missing read after the previous write')
        self.x[:,1:] = self.x[:,:-1].copy()
        self.x[:,::8] = np.diag(du)
        self.pending = self.w@self.x.T
        return weights(self.logs)@self.pending

    def observe(self, dq):
        if self.pending is None:
            raise RuntimeError('Unexpected measurement')
        delta = dq-self.pending
        self.pending = None
        projected = self.p@self.x.T
        scale = self.x@projected+np.eye(3)
        sign, logdet = np.linalg.slogdet(scale)
        assert np.all(sign>0)
        inverse = np.linalg.inv(scale)
        residual = delta/STEP
        length = np.einsum('na,nab,nb->n',residual,inverse,residual)
        loss = length if self.gaussian else 7.*np.log1p(length/4.)
        self.logs -= .5*(logdet+loss)
        gain = projected@inverse
        self.w += np.einsum('nij,nj->ni',gain,delta)
        self.p -= gain@projected.transpose(0,2,1)

    def run(self, du, q):
        predictions,probs = [],[]
        for i,d in enumerate(du):
            predictions.append(self.predict(d))
            self.observe(q[i+1]-q[i])
            probs.append(weights(self.logs))
        err = np.abs(np.array(predictions)-np.diff(q,axis=0))/STEP
        return dict(error=err.mean(1).tolist(),prob=np.array(probs).tolist())

    def state(self,i):
        return np.r_[self.w[i],self.p[i].ravel()]


class Router:
    def __init__(self, prior, capacity=MAX, gaussian=False):
        if capacity<1:
            raise ValueError('Need at least one memory')
        self.prior = prior.copy()
        self.capacity = capacity
        self.gaussian = gaussian
        self.stored = {}
        self.next_key = 0

    def movement(self, du, q, masked=False):
        # Insertion order is last use. The previous winner is last among old keys.
        keys = list(self.stored)
        if masked:
            keys = keys[-1:]
        n = len(keys)
        p = np.ones(n+1)
        if n:
            p *= .1/n
            p[n-1] = .9
        scratch = Scratch([self.stored[k] for k in keys]+[self.prior],p,self.gaussian)
        data = scratch.run(du,q)
        j = int(np.argmax(scratch.logs))
        key = self.next_key if j==n else keys[j]
        data.update(keys=keys+[self.next_key],selected=key)
        if not masked:
            if key in self.stored:
                del self.stored[key]
            else:
                self.next_key += 1
                if len(self.stored)==self.capacity:
                    del self.stored[next(iter(self.stored))]
            self.stored[key] = scratch.state(j)
        return data
