"""CL379. Non-expanding response functions with online likelihood weights."""
from itertools import product
import numpy as np

# A distribution over motoring limits, response fraction and input timing.
CAP,GAIN,PHASE = np.array(list(product((.030,.045,.060,.075),(.5,1.,1.5),(0.,.5,1.)))).T[:,:,None]


class Memory:
    def __init__(self):
        self.weights = np.full((len(CAP),5),1./len(CAP))
        self.n = 0

    def step(self,q,v,ref,change,observed=None):
        delta = np.clip(GAIN*(ref-q+PHASE*change),-CAP,CAP)
        estimate = (self.weights*delta).sum(0)
        if observed is not None:
            # Soft, heavy-tailed likelihood allows occasional impacts and
            # reversals. Keep a little mass on alternatives after each read.
            residual = (observed-delta)/.006
            post = self.weights/(1.+residual**2)
            self.weights = .995*post/post.sum(0)+.005/len(CAP)
            self.n += 1
        return estimate
