"""Validate a saved inverse against a fresh one, using newly completed movements."""
from collections import deque

import numpy as np

from .bounce_body import UNIT


def snapshot(learner):
    """All even-horizon CL646 coefficients as of this acknowledged exchange."""
    p = learner.proj
    h = learner.horizons-1
    gram = p @ learner.model.gram[h] @ p.transpose(0,2,1)
    rhs = p @ learner.model.rhs[h,:,None]
    fitted = np.linalg.solve(gram,rhs)[:,:,0]
    w = learner.weights()[:,None]
    return (1-w)*learner.prior+w*fitted


class Recall:
    """One output, two competing motor fits. Only the persistent one is saved."""
    def __init__(self,carry,fresh,*,displaced=False):
        if (carry is fresh or carry.model is fresh.model or fresh.model.n or
                carry.tick is not None or fresh.tick is not None or
                not np.array_equal(carry.stride,fresh.stride) or
                not np.array_equal(carry.prior,fresh.prior)):
            raise ValueError("Expected independent fits with a common starting prior")
        self.carry,self.fresh = carry,fresh
        self.model,self.stride = carry.model,carry.stride
        self.displaced = displaced
        self.size = len(carry.horizons)
        self.pending = deque(maxlen=self.size)
        self.advantage = np.zeros(self.size)
        self.distance = np.zeros(self.size)
        self.loss = np.zeros((3,self.size))
        self.count = np.zeros(self.size,dtype=int)
        self.motion_loss = np.zeros_like(self.loss)
        self.motion_count = np.zeros_like(self.count)
        self.calls = self.used = 0
        self.first = None
        self.model.coefficient = self.coefficient

    def reset(self):
        # A session resets temporal state on exit, including optical expiry.
        # Preserve completed comparisons for inspection after the last cycle.
        # A new drop gets a new Recall, only carry.export() crosses drops.
        self.carry.reset()
        self.fresh.reset()
        self.pending.clear()

    def export(self):
        return self.carry.export()

    def weights(self):
        alpha = np.clip(self.advantage/(5+self.distance),0.,1.)
        return np.roll(alpha,self.size//2) if self.displaced else alpha

    def coefficient(self,h):
        local = self.fresh.coefficient(h)
        if h%2:
            return local
        w = self.weights()[h//2-1]
        self.calls += 1
        if w==0:
            return local
        self.used += 1
        if self.first is None:
            self.first = self.carry.tick
        return local+w*(self.carry.coefficient(h)-local)

    def acknowledge(self,reference):
        self.carry.acknowledge(reference)
        self.fresh.acknowledge(reference)
        self.pending.append((snapshot(self.fresh),snapshot(self.carry),self.weights()))

    def observe(self,tick,q,reference,*,valid=None):
        try:
            self.carry.observe(tick,q,reference,valid=valid)
            self.fresh.observe(tick,q,reference,valid=valid)
        except Exception:
            self.reset()
            raise
        n = len(self.pending)
        if not n:
            return
        motor = self.carry
        rows = np.stack(list(reversed(motor.history)))
        # The coefficient for h=2 is one acknowledgement old, h=4 two,
        # and so on. Each coefficient predates all outcomes it is scored on.
        a,b,w = zip(*[(item[0][i],item[1][i],item[2][i])
                      for i,item in enumerate(reversed(self.pending))])
        delta = (motor.previous-rows[:,0])/(motor.horizons[:n,None]*self.stride)
        x = np.concatenate((delta[:,None],np.broadcast_to(motor.start[2],(n,1,5)),
                            rows[:,1:5]),axis=1)
        residual = (np.einsum("khi,hij->khj",np.array([a,b]),x)-rows[:,5])*self.stride/UNIT
        local,saved = np.where(motor.pairs,residual,0.)
        blend = local+np.asarray(w)[:,None]*(saved-local)
        squared = np.stack((local,saved,blend))**2
        errors = squared.sum(axis=2)
        moved = (abs(rows[:,5]) > 1.e-8) & motor.pairs
        self.motion_count[:n] += moved.sum(axis=1)
        self.motion_loss[:,:n] += (squared*moved).sum(axis=2)
        self.loss[:,:n] += errors
        self.advantage[:n] += errors[0]-errors[1]
        self.distance[:n] += ((saved-local)**2).sum(axis=1)
        self.count[:n] += motor.pairs.sum(axis=1)

    def errors(self):
        """Prediction RMS in encoder counts. Separate stationary joint labels."""
        def error(loss,count):
            n = int(count.sum())
            if not n:
                return None
            rms = np.sqrt(loss.sum(axis=1)/n)
            return dict(pairs=n,**dict(zip(("fresh","saved","blend"),rms.round(6).tolist())))
        return dict(rms_ticks=error(self.loss,self.count),
                    short_rms_ticks=error(self.loss[:,:7],self.count[:7]),
                    motion_rms_ticks=error(self.motion_loss,self.motion_count),
                    hold_rms_ticks=error(np.maximum(self.loss-self.motion_loss,0.),
                                         self.count-self.motion_count))

    def summary(self):
        return dict(calls=self.calls,weighted=self.used,first_tick=self.first,
                    pairs=int(self.count.sum()),weights=self.weights().round(6).tolist(),
                    squared_ticks=self.loss.sum(axis=1).round(6).tolist(),
                    short_squared_ticks=self.loss[:,:7].sum(axis=1).round(6).tolist())
