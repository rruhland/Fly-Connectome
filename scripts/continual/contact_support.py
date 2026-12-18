"""CL451. Fit the strength of a displacement correction from table outcome contrast."""
import numpy as np
from . import reciprocal


def estimate(data,shuffle=False):
    keep = data['a']<=2
    n,rel,won = (data[key][keep] for key in ('n','offset','won'))
    if shuffle:
        won = np.random.default_rng(451).permutation(won)
    tangent = rel-n*(rel*n).sum(1,keepdims=True)
    r2 = np.square(tangent).sum(1)
    return float(1-r2[won.astype(bool)].mean()/r2[~won.astype(bool)].mean())


class Player(reciprocal.Player):
    def __init__(self,base,gain):
        super().__init__(base.arm,np.stack((base.stride,base.lo,base.hi)),
                         base.model,base.effect,base.learn)
        self.gain = gain

    def update(self,observed):
        super().update(observed)
        _,xy,v = observed
        delta = np.r_[xy-self.center[:2],0.]
        lateral = delta-self.axis*(delta@self.axis)
        duration = 2*self.scale/9.81
        self.cue = (v+self.gain*lateral/duration)[None,:]
