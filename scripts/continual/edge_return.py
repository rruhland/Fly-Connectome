"""CL1992. Direct rates with an active optical displacement, no court state."""
import numpy as np
from . import field_rates as rates

# Basic evidence scales in radians, metres, and metres/second.
TILT, OFFSET, DRIFT = .040, .050, .130
TYPES = ("bounds", "coordinate", "translate", "follow")
CUES = ("all", "tilt", "side", "invert", "tilt_flip", "side_flip", "none", "offset", "velocity")


def evidence(tilt, lateral, drift, mode):
    if mode not in CUES:
        raise ValueError("Unknown lateral observations")
    raw = np.column_stack([tilt/TILT, lateral/OFFSET, drift/DRIFT]).clip(-2.,2.)
    if mode=="none":
        raw *= 0.
    elif mode=="tilt":
        raw[:,1:] = 0.
    elif mode=="side":
        raw[:,0] = 0.
    elif mode=="offset":
        raw[:,2] = 0.
    elif mode=="velocity":
        raw[:,1] = 0.
    elif mode=="invert":
        raw *= -1.
    elif mode=="tilt_flip":
        raw[:,0] *= -1.
    elif mode=="side_flip":
        raw[:,1:] *= -1.
    return raw


class Frame:
    """A bounded, low-pass displacement of the feedback coordinates only."""
    def __init__(self, n, kind="coordinate", cues="all"):
        if kind not in TYPES or cues not in CUES:
            raise ValueError("Unknown frame")
        self.kind = kind
        self.cues = cues
        self.drift = np.zeros(n)
        self.center = np.zeros((n,3))
        self.last = np.zeros_like(self.center)

    def read(self, tilt, lateral, velocity, fresh):
        update = .45*(velocity.clip(-.38,.38)-self.drift)
        self.drift += np.where(fresh,update,0.)
        return evidence(tilt,lateral,self.drift,self.cues)

    def rates(self, w, ref, rate, q, dq, gap, speed, goal, active):
        """Keep actual reference, braking, held receipt and expiry authoritative."""
        goal = np.clip(goal,-29.,29.)
        delta = np.clip(.40*(goal-self.center),-4.,4.)
        delta = np.where(active[:,None],delta,0.)
        x = self.center
        v = self.last
        if self.kind=="bounds":
            raw = rates.rates(w,ref,rate,q,dq,gap,speed)
            base = rates.bound(raw,ref-x,rate)
        elif self.kind=="coordinate":
            base = rates.rates(w,ref-x,rate,q-x,dq,gap,speed)
        else:
            base = rates.rates(w,ref-x,rate-v,q-x,dq-v,gap,speed)
            base = base+delta
        step = rates.bound(base,ref,rate)
        if self.kind=="follow":
            delta = np.clip(step-(base-delta),np.minimum(delta,0.),np.maximum(delta,0.))
        self.center = x+delta
        self.last = delta
        return np.where(active[:,None],step,0.)
