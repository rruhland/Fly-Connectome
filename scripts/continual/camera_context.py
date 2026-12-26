"""Recall statistics of similar camera histories at their first usable trio."""
from collections import deque

import numpy as np

from .camera_future import DIM,Fit,Learner


def describe(trio):
    a,b,c = trio
    deltas = np.diff([m.frame for m in trio])
    motion = np.diff([[m.dx,m.gap] for m in trio],axis=0)*33./deltas[:,None]
    return np.r_[a.dx,a.gap,motion.ravel(),c.read-c.frame,deltas]


class Context(Learner):
    def __init__(self,prior,donors,clock=True,limit=64):
        self.donors = np.array(donors,dtype=float)
        if (self.donors.ndim!=2 or self.donors.shape[1]!=9 or not len(self.donors)
                or not np.isfinite(self.donors).all() or limit<1):
            raise ValueError('Invalid source contexts')
        self.width = 9 if clock else 6
        self.scale = np.maximum(self.donors.std(axis=0),[.1,.1,.1,.1,.1,.1,2.,2.,2.])
        self.records = deque(maxlen=limit)
        self.key = None
        super().__init__(prior)

    def start(self):
        if self.key is not None and self.reset.n:
            # The reset model contains exactly this activation plus its prior.
            # Never store statistics recalled from a previous activation.
            self.records.append((self.key,self.reset.gram-8*np.eye(DIM),self.reset.target-8*self.prior))
        self.key = None
        self.mass = 0.
        self.online = Fit(self.prior)
        super().start()

    def recall(self):
        def distance(v):
            return np.square(((v-self.key)/self.scale)[...,:self.width]).sum(axis=-1)
        width = max(1.e-8,float(distance(self.donors).min()))
        for key,xx,xy in self.records:
            w = float(np.exp(-2*distance(key)/width))
            self.mass += w
            self.online.gram += w*xx
            self.online.target += w*xy

    def observe(self,m):
        pred,lesson = super().observe(m)
        if pred is not None and self.key is None:
            # This is the first forecast. No labels yet. The queued entry
            # and the returned forecast share the corrected prediction.
            assert not self.reset.n and self.pending[-1][2] is pred
            self.key = describe(self.trio)
            self.recall()
            x = self.pending[-1][1]
            pred['pred']['online'] = (np.asarray(pred['pred']['linear'])+x@self.online.weights()).tolist()
        if pred is not None:
            pred['mass'] = self.mass
        return pred,lesson
