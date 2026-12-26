"""CL1354. Route learning to a response profile using only its forecast errors."""
from copy import deepcopy
import numpy as np

from .servo_state import Body,STEP


class Memory:
    def __init__(self,prior):
        self.prior = prior
        self.pooled = Body(prior)
        self.archive = []

    def begin(self):
        self.live = [Body(self.prior),self.pooled,*map(deepcopy,self.archive)]
        for m in self.live:
            m.reset()
        n = len(self.archive)
        self.base = np.r_[1.,1.,np.full(n,1/max(1,n))]
        self.base /= self.base.sum()
        self.loss = np.zeros(n+2)
        self.total = np.zeros(n+2)
        self.pending = self.previous = None

    def tick(self,u,q):
        u,q = np.asarray(u,float),np.asarray(q,float)
        if u.shape!=(3,) or q.shape!=(3,) or not np.isfinite([u,q]).all():
            raise ValueError('Need three requested and measured joint angles')
        if self.pending is not None:
            cost = np.minimum(abs(self.pending-(q-self.previous))/STEP,5.).mean(axis=1)
            self.loss = .97*self.loss+cost
            self.total += cost
        self.pending = np.stack([m.tick(u,q)['adaptive'] for m in self.live])
        self.previous = q.copy()
        pi = self.base*np.exp(self.loss.min()-self.loss)
        self.weights = pi/pi.sum()
        return dict(recall=self.weights@self.pending,uniform=self.base@self.pending,
                    reset=self.pending[0],pooled=self.pending[1])

    def finish(self):
        # Break ties in favor of reusing a profile. The general pool always learns.
        chosen = min([*range(2,len(self.live)),0],key=lambda i:self.total[i])
        if chosen:
            self.archive[chosen-2] = self.live[chosen]
            return chosen-2
        if len(self.archive)<4:
            self.archive.append(self.live[0])
            return len(self.archive)-1
        return None
