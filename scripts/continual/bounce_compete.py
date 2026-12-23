"""Choose how strongly to use verified motor experience at each horizon."""
from dataclasses import dataclass

import numpy as np

from .bounce_issued import Issued


@dataclass
class Memory:
    """Completed intervals only. All temporal state belongs to a single encounter."""
    gram: np.ndarray
    rhs: np.ndarray
    evidence: np.ndarray
    count: np.ndarray
    updates: int


class Competitive(Issued):
    """Evaluate inverse commands against measured consequences before each fit."""
    def __init__(self, player, memory=None, *, broken=False):
        super().__init__(player, broken=broken)
        self.horizons = 2*np.arange(1,self.history.maxlen+1)
        # CL646 shared_moments.projection, batched without the study imports.
        self.proj = np.tile(np.eye(8)[[0,2,4,5,6,7]],(len(self.horizons),1,1))
        self.proj[:,0,1] = 1./self.horizons
        self.original = self.model.coefficient
        self.prior = np.stack([self.original(h) for h in self.horizons])
        self.evidence = np.zeros(len(self.prior))
        self.count = np.zeros(len(self.prior),dtype=int)
        self.selector = None
        self.baseline = None
        if memory is not None:
            for dest, source in ((self.evidence,memory.evidence),(self.count,memory.count),
                                 (self.model.gram,memory.gram),(self.model.rhs,memory.rhs)):
                if source.shape != dest.shape or not np.isfinite(source).all():
                    raise ValueError("Invalid motor memory")
                dest[:] = source
            self.model.n = memory.updates
        self.model.coefficient = self.coefficient

    def export(self):
        return Memory(self.model.gram.copy(), self.model.rhs.copy(),
                      self.evidence.copy(), self.count.copy(), self.model.n)

    def recheck(self):
        """Keep the pooled inverse. Require evidence on this drop to trust it."""
        if self.tick is not None or self.baseline is not None or self.selector is not None:
            raise ValueError("Expected a fresh competition")
        self.baseline = self.evidence.copy(),self.count.copy()

    def weights(self):
        if self.selector is not None:
            return self.selector.weights(self.last)
        # Scale by absolute action error. Shrink short records towards the
        # table. A zero or negative measured advantage keeps the prior.
        evidence,count = self.evidence,self.count
        if self.baseline is not None:
            evidence = evidence-self.baseline[0]
            count = count-self.baseline[1]
        return np.clip(evidence/(8+np.sqrt(count)),0.,1.)

    def coefficient(self,h):
        if h%2:
            return self.original(h)
        i = h//2-1
        w = self.weights()[i]
        if w == 0:
            return self.prior[i].copy()
        return (1-w)*self.prior[i]+w*self.original(h)

    def observe(self,tick,q,reference,*,valid=None):
        n = len(self.history)
        if n:
            # Snapshot small projected systems before Issued fits this row.
            p = self.proj[:n]
            h = self.horizons[:n]-1
            gram = p @ self.model.gram[h] @ p.transpose(0,2,1)
            rhs = p @ self.model.rhs[h,:,None]
            coef = np.linalg.solve(gram,rhs)[:,:,0]
        super().observe(tick,q,reference,valid=valid)
        if not n:
            return
        rows = np.stack(list(reversed(self.history)))
        # CL646 projection maps (reference delta, end tracking error) to
        # achieved displacement relative to the initial reference.
        delta = (self.previous-rows[:,0])/((h+1)[:,None]*self.stride)
        x = np.concatenate((delta[:,None],np.broadcast_to(self.start[2],(n,1,5)),
                            rows[:,1:5]),axis=1)
        labels = np.roll(rows[:,5],1,axis=1) if self.broken else rows[:,5]
        def error(c):
            residual = np.einsum("hi,hij->hj",c,x)-labels
            return np.where(self.pairs,abs(residual),0.).sum(axis=1)
        old, new = error(self.prior[:n]), error(coef)
        advantage = (old-new)/(.01+old+new)
        support = self.pairs.any(axis=1)
        self.evidence[:n] += advantage
        self.count[:n] += support
        if self.selector is not None:
            self.selector.update(rows[:,4],advantage,support)
