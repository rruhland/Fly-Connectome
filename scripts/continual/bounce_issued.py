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
        self.reset()

    def reset(self):
        self.history.clear()
        self.start = self.expected = self.tick = self.previous = None
        self.last = np.zeros(5)

    def observe(self, tick, q, reference):
        if self.start is not None:
            raise RuntimeError("Acknowledge or discard the pending sample")
        q, ref = vector(q),vector(reference)
        if self.tick is not None:
            if tick-self.tick != 2 or not np.allclose(self.expected,ref,rtol=0.,atol=1.e-8):
                self.reset()
                raise ValueError("Discontinuous action history")
        self.tick = tick
        motion = (q-self.previous)/(2*self.stride) if self.previous is not None else np.zeros(5)
        self.previous = q
        # A hold tick separates consecutive bus commands.
        self.start = np.stack((ref,(q-ref)/self.stride,motion,np.zeros(5),self.last))
        if self.history:
            rows = np.stack(list(reversed(self.history)))
            n = len(rows)
            horizons = 2*np.arange(1,n+1)
            delta = (ref-rows[:,0])/(horizons[:,None]*self.stride)
            end = np.broadcast_to(self.start[1:4],(n,3,5))
            x = np.concatenate((delta[:,None],end,rows[:,1:5]),axis=1)
            y = rows[:,5]
            if self.broken:
                y = np.roll(y,1,axis=1)
            self.model.gram[horizons-1] += x@x.transpose(0,2,1)
            self.model.rhs[horizons-1] += (x@y[...,None])[...,0]
            self.model.n += n*5

    def acknowledge(self, reference):
        if self.start is None:
            raise RuntimeError("No sampled state")
        self.expected = vector(reference)
        self.last = (self.expected-self.start[0])/self.stride
        self.history.append(np.vstack((self.start,self.last)))
        self.start = None
