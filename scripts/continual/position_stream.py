"""CL224. Estimate motion after the incoming camera ceases to supply velocity."""
from copy import deepcopy
import numpy as np
from . import arrival_clock as cam


def difference(positions):
    for i,x in enumerate(positions):
        if i<2 or x is None or positions[i-2] is None:
            yield None
            continue
        yield np.r_[x,30.*(np.asarray(x)-positions[i-2])]


def midpoint(packet):
    p = packet.copy()
    v = packet[3:]
    p[3:] += (-.13*np.linalg.norm(v)*v-[0.,0.,9.81])/60
    return p


def forecast(packet,lag):
    f,x = cam.features(packet)
    f[2] += lag/60.
    return f,x


class Player:
    def __init__(self,prior,positions):
        self.position = positions
        self.prior = prior
        self.models = dict(online=deepcopy(prior),cold=cam.Memory())
        self.fast = {k:cam.Memory(4) for k in ('adapt','reset','wins','faults')}
        self.last = np.zeros(6)

    def read(self,packet,start):
        lag = 2 if self.position else 0
        f,x = forecast(packet,lag)
        base = self.prior.predict(f,x)
        proposals = dict(drag=f,frozen=base)
        proposals.update({k:m.predict(f,x) for k,m in self.models.items()})
        v = np.r_[1.,np.asarray(packet[3:])-[0.,-4.5,-1.]]
        if self.position:
            if start:
                self.fast['reset'] = cam.Memory(4)
            proposals.update({k:m.predict(base,v) for k,m in self.fast.items()})
            proposals.update(last=base+self.last,analytic=forecast(midpoint(packet),lag)[0])
        else:
            proposals['delay'] = base
        self.pending = f,x,base,v
        return proposals

    def write(self,target,legal):
        f,x,base,v = self.pending
        del self.pending
        if target is None:
            return
        for m in self.models.values():
            m.observe(f,x,target)
        if self.position:
            self.last = target-base
            for k,m in self.fast.items():
                if k=='wins' and not legal[k] or k=='faults' and legal[k]:
                    continue
                m.observe(base,v,target)
