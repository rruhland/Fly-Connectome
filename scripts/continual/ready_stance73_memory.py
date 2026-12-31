"""Learn persistent optical deflection apart from incoming motion and own actions."""
import numpy as np


def state(before,bias,n):
    # The incoming prior represents different release tendencies. The
    # deflection prior belongs to the currently observed installation.
    return np.array([1.,bias/(.35+n)/.18,before/(2.+n)/.10])


class Memory:
    def __init__(self,parameters,mode="carry"):
        if mode not in ("carry","frozen","first","opposite","legacy","earlier"):
            raise ValueError("unknown experience rule")
        self.mode=mode
        self.response=np.array(parameters["response"],float)
        self.readout=np.array(parameters["readout"],float)
        if (self.response.shape!=(2,) or self.readout.shape!=(3,) or
                not np.isfinite(np.r_[self.response,self.readout]).all()):
            raise ValueError("invalid earlier experience")
        self.n=0
        self.before=self.bias=0.

    def save(self):
        return [self.n,self.before,self.bias]

    def propose(self):
        if self.mode=="legacy":
            level=0
        elif self.mode=="earlier":
            level=-8
        else:
            level=float(self.readout@state(self.before,self.bias,self.n))
            level=round(float(np.clip(level,-16.,16.)))
        return np.array([0,level,level])

    def receive(self,reading,posture):
        if self.mode in ("frozen","legacy","earlier") or self.mode=="first" and self.n:
            return
        if reading is None:
            return
        if not np.array_equal(posture,self.propose()):
            raise ValueError("unacknowledged reference")
        velocity,deflected=reading
        if not (np.isfinite(reading).all() and abs(velocity)<1. and abs(deflected)<1.5):
            return
        extra=deflected-self.response@np.array([velocity,posture[1]])
        self.before+=float(np.clip(velocity,-.3,.3))
        self.bias+=float(np.clip(extra,-.45,.45))*(1 if self.mode!="opposite" else -1)
        self.n+=1
