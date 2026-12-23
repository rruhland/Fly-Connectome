"""Fit the table inverse only on explicitly acknowledged command intervals."""
from collections import deque

import numpy as np

from .bounce_body import vector


class Issued:
    """Separate the player's desired trajectory from physical evidence.

    The frozen CL694 command generator still computes its internal trajectory.
    This object alone updates its regression. At 30 Hz, measure only even
    horizons in the 60 Hz table basis. Never invent intermediate encoders.
    """
    def __init__(self, player, *, broken=False):
        self.model = model = player.model
        if model.n or model.recent:
            raise ValueError("Install on a fresh player")
        model.role = "frozen"
        player.learn = False
        self.broken = broken
        self.stride = vector(model.stride)
        self.history = deque(maxlen=len(model.gram)//2)
        self.validity = deque(maxlen=self.history.maxlen)
        self.eligibility = None
        self.reset()

    def reset(self):
        self.history.clear()
        self.validity.clear()
        self.previous_valid = np.ones(5,dtype=bool)
        self.pairs = None
        self.start = self.expected = self.tick = self.previous = None
        self.last = np.zeros(5)

    def observe(self, tick, q, reference, *, valid=None):
        if self.start is not None:
            raise RuntimeError("Acknowledge or discard the pending sample")
        q, ref = vector(q),vector(reference)
        valid = np.ones(5,dtype=bool) if valid is None else np.asarray(valid)
        if valid.shape!=(5,) or valid.dtype!=bool:
            raise ValueError("Expected five validity flags")
        if self.tick is not None:
            if tick-self.tick != 2 or not np.allclose(self.expected,ref,rtol=0.,atol=1.e-8):
                self.reset()
                raise ValueError("Discontinuous action history")
        self.tick = tick
        motion = (q-self.previous)/(2*self.stride) if self.previous is not None else np.zeros(5)
        self.previous = q
        # Both endpoints use measured velocity as well as position. A bad
        # encoder invalidates this axis here and on the next difference.
        # An intervening sample is unnecessary for longer endpoint pairs.
        self.current_valid = self.previous_valid & valid
        self.previous_valid = valid.copy()
        # A hold tick separates consecutive bus commands.
        self.start = np.stack((ref,(q-ref)/self.stride,motion,np.zeros(5),self.last))
        if self.history:
            rows = np.stack(list(reversed(self.history)))
            n = len(rows)
            horizons = 2*np.arange(1,n+1)
            delta = (ref-rows[:,0])/(horizons[:,None]*self.stride)
            end = np.broadcast_to(self.start[1:4],(n,3,5))
            x = np.concatenate((delta[:,None],end,rows[:,1:5]),axis=1)
            self.pairs = np.asarray(list(reversed(self.validity))) & self.current_valid
            if self.eligibility is not None:
                self.pairs &= self.eligibility(rows,q,self.stride)
            x = np.where(self.pairs[:,None,:],x,0.)
            y = rows[:,5]
            if self.broken:
                y = np.roll(y,1,axis=1)
            self.model.gram[horizons-1] += x@x.transpose(0,2,1)
            self.model.rhs[horizons-1] += (x@y[...,None])[...,0]
            self.model.n += int(self.pairs.sum())

    def acknowledge(self, reference):
        if self.start is None:
            raise RuntimeError("No sampled state")
        self.expected = vector(reference)
        self.last = (self.expected-self.start[0])/self.stride
        self.history.append(np.vstack((self.start,self.last)))
        self.validity.append(self.current_valid)
        self.start = None
