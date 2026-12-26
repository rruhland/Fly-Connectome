"""Small protected response filters. Each observation scores the last actual write."""
import numpy as np
from .cross_axis import Response, STEP


class Bank:
    def __init__(self,prior,limit=16):
        if limit<1:
            raise ValueError('Positive memory size required')
        self.prior = prior
        self.limit = limit
        self.base = np.array(prior['mean']).reshape(3,8)
        self.pooled = Response(prior,'ordinary')
        self.saved = []
        self.start()

    def start(self):
        self.taps = np.zeros((3,8))
        self.local = Response(self.prior,'ordinary')
        self.last = None
        self.sent = np.zeros(3)
        self.pool = np.stack([self.base,*self.saved])
        self.loss = np.zeros(len(self.pool))

    def read(self,q):
        q = np.asarray(q,float)
        if q.shape!=(3,) or not np.isfinite(q).all():
            raise ValueError('Three joint readings required')
        if self.last is not None:
            target = q-self.last
            err = np.einsum('nij,ij->ni',self.pool,self.taps)-target
            self.loss = .97*self.loss+np.minimum(abs(err)/STEP,5.).sum(axis=1)
            self.local.update(self.taps,target)
            self.pooled.update(self.taps,target)
        self.last = q.copy()

    def issue(self,u):
        u = np.asarray(u,float)
        if u.shape!=(3,) or not np.isfinite(u).all():
            raise ValueError('Three commands required')
        self.taps[:,1:] = self.taps[:,:-1].copy()
        self.taps[:,0] = u-self.sent
        self.sent = u.copy()

    def filters(self):
        p = np.exp(self.loss.min()-self.loss)
        return dict(table=self.base,local=self.local.w.reshape(3,8),pooled=self.pooled.w.reshape(3,8),
                    recall=np.einsum('n,nij->ij',p/p.sum(),self.pool))

    def end(self):
        if self.last is not None and not np.array_equal(self.base.ravel(),self.local.w):
            self.saved = [*self.saved,self.local.w.reshape(3,8).copy()][-self.limit:]

    def travel(self,w,actions):
        """Four or fewer future changes evaluated on a copy of the observed history."""
        x = self.taps.copy()
        u = self.sent
        total = np.zeros(3)
        for a in actions:
            x[:,1:] = x[:,:-1].copy()
            x[:,0] = a-u
            total += (x*w).sum(axis=1)
            u = a
        return total
