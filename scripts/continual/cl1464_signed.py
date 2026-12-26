"""CL1464. Vertical component of CL598 for archived public contact forecasts."""
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/cl1464_signed')
OLD = Path('artifacts/cl598_side_transfer')
UNIT = 2*np.pi/4096
READY = np.rint(np.array([.01689,-.49254,-.48437,.9769,-.73672])/UNIT)*UNIT
MODES = ('recorded','updating','frozen','empty','zero','next','opening')


def constrain(wanted,last,origin):
    """Both modern absolute bounds plus the eight-count receipt change."""
    lo = np.maximum(np.maximum(origin-34,-34),last-8)
    hi = np.minimum(np.minimum(origin+34,34),last+8)
    return np.clip(np.rint(wanted),lo,hi).astype(int)


def table():
    """Construct the actual earlier readout. Do not import the simulator for grading."""
    from . import snapshot_replay, gravity_axis
    with np.load(gravity_axis.source.split.DATA,allow_pickle=False) as fit:
        slope = gravity_axis.fit(fit,'success')
    base = snapshot_replay.restore()
    base.effect = np.array([[slope],[0.]])
    return base


class Signed:
    """No geometry, collision or hidden response parameters at the controller input."""
    def __init__(self,base,mode,origin):
        if mode not in MODES[1:]:
            raise ValueError('Unknown response')
        self.p = p = deepcopy(base)
        self.mode = mode
        p.learn = mode!='frozen'
        if mode=='empty':
            p.model = type(p.model)(p.stride)
        if mode=='zero':
            p.effect[0,0] = 0.
        self.origin = self.sent = np.array(origin,dtype=int)
        self.last = None
        self.first = None
        self.done = False
        self.initial = p.model.n

    def read(self,now,encoder,request,horizon,proposal):
        """One call after release acceptance and before expiry. SI time, encoder counts."""
        if self.done:
            self.sent = constrain(proposal,self.sent,self.origin)
            return self.sent
        p = self.p
        q = READY.copy()
        q[1:4] += encoder*UNIT
        if self.last is None:
            p.begin(q)
            self.last = q
        if request:
            left = request['time']-.5-now
            if self.mode=='next' and horizon is not None:
                left = horizon/30
            if self.first is None:
                self.first = left
            # The packet is received on this exchange. The earlier of two
            # internal ticks uses the previous encoder retained by the bus.
            p.deadline = p.tick+1+60*left
            # CL588 overwrites the axial cue by signed approach velocity.
            # The transverse channel is ablated, so its scale is immaterial.
            p.cue = (p.axis*request['incoming'])[None,:]
            p.scale = max(.25,abs(request['incoming']))
        if self.mode=='opening' and p.deadline is not None and p.tick>=p.deadline+2:
            self.done = True
            self.sent = constrain(proposal,self.sent,self.origin)
            return self.sent
        for sample in (self.last,q):
            p.model.observe(sample,p.ref,p.learn)
            rate = np.zeros(5)
            if p.deadline is not None and p.tick < p.deadline+2:
                rate[1:4] = np.clip(p.read(sample),-p.limit,p.limit)[1:4]
            p.model.record(rate)
            p.ref = np.clip(p.ref+p.stride*rate,p.lo,p.hi)
            p.tick += 1
        self.last = q
        target = self.origin+(p.ref-p.rest)[1:4]/UNIT
        self.sent = constrain(target,self.sent,self.origin)
        return self.sent
