"""CL1892. Estimate remaining energy from one earlier public rebound."""
from dataclasses import dataclass, field

import numpy as np
from . import context_reuse as reader

ROLES = ("carry","reset","recent","reverse","constant","exchange")
SHAPE = (4,5)
REF = .69
SPEED = np.sqrt(2*9.81*.045)


@dataclass
class Memory:
    keys: list = field(default_factory=list)
    values: list = field(default_factory=list)

    def choose(self,body,origin,role):
        current = reader.key(body,origin)
        if role not in ROLES:
            raise ValueError(role)
        if role=="reset":
            return None,None
        for j in range(len(self.values)-1,-1,-1):
            if role=="recent" or np.max(np.mean((self.keys[j]-current)**2,axis=1))<=1.:
                # Exchange among prior experiences only. One prior lesson is unchanged.
                i = (j+1)%len(self.values) if role=="exchange" else j
                return i,REF if role=="constant" else self.values[i]
        return None,None

    def add(self,body,origin,lesson):
        if lesson is not None and 0<lesson["ratio"]<float("inf"):
            self.keys.append(reader.key(body,origin))
            self.values.append(float(lesson["ratio"]))


def basis(frames,ratio,reverse=False):
    if not frames or ratio is None:
        return np.zeros((len(frames),4)),0.
    opening = frames[0]["opening"]
    speed = opening["rise"]/opening["ratio"]
    deficit = np.clip((SPEED-speed*np.clip(ratio,.4,.9)**2)/.28,-1.5,1.5)
    if reverse:
        deficit = -deficit
    lead = np.array([f["choice"]["originalH"] for f in frames])
    phase = np.exp(-.5*((lead[:,None]-np.array([8.,5.,2.,-.5]))/1.65)**2)
    phase /= np.maximum(1.,phase.sum(1,keepdims=True))
    return phase,deficit


def apply(x,w,features,origin):
    if w.shape[1:]!=SHAPE:
        raise ValueError("Malformed rate array")
    b,d = features
    y = np.broadcast_to(x,(len(w),*x.shape)).copy()
    u = b@w
    shift = u[:,:,0]+d*u[:,:,1]+np.mean(origin)/14.*u[:,:,2]
    y[:,:,2::11] += shift[:,:,None]
    y[:,:,3::11] += u[:,:,3:4]
    y[:,:,5::11] += u[:,:,4:5]
    return y
