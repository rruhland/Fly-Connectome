"""A causal per-axis observer for discontinuous but finite encoder readings."""
import numpy as np

from .bounce_body import vector


class Feedback:
    """Learn the fraction of the previous tracking gap closed per exchange.

    A stationary joint remains credible even with a growing reference error.
    An abrupt excursion gets one sample for confirmation. Estimate only the
    suspect axes and exclude that interval from regression.
    """
    def __init__(self, *, previous_only=False):
        self.previous_only = previous_only
        self.last = self.pending = None
        self.mask = np.zeros(5,dtype=bool)
        self.spread = np.full(5,np.deg2rad(.12))
        self.weight = np.full(5,np.deg2rad(.6)**2)
        self.cross = self.weight*.5
        self.replaced = 0

    @property
    def gain(self):
        return np.clip(self.cross/self.weight,0.,1.)

    def observe(self,measured,reference):
        q,ref = vector(measured),vector(reference)
        if self.last is None:
            self.last = q.copy()
            return q
        gap = ref-self.last
        forecast = self.last+self.gain*gap
        residual = abs(q-forecast)
        # Distance to the interval between previous pose and issued target.
        distance = abs(q-np.clip(q,np.minimum(self.last,ref),np.maximum(self.last,ref)))
        threshold = np.maximum(np.deg2rad(.8),5*self.spread)
        suspect = distance > threshold
        if self.pending is not None:
            confirmed = self.mask & (abs(q-self.pending) <= threshold)
            suspect &= ~confirmed
        clean = ~(suspect | self.mask)
        self.spread[clean] += .08*(residual[clean]-self.spread[clean])
        self.cross[clean] = .98*self.cross[clean]+gap[clean]*(q-self.last)[clean]
        self.weight[clean] = .98*self.weight[clean]+gap[clean]**2
        # Keep a small denominator even after an extended stationary window.
        self.weight = np.maximum(self.weight,1.e-12)
        self.pending,self.mask = q.copy(),suspect
        self.replaced += int(suspect.sum())
        q[suspect] = (self.last if self.previous_only else forecast)[suspect]
        self.last = q.copy()
        return q
