"""CL2066. A public optical correction to an ongoing five-axis ordinary movement."""
import numpy as np

from . import intercept_memory as motor, rival_transit53 as transit
from .rival_glide59 import handover, smooth

K = transit.K


def glimpse(forecast, packets):
    """Read only cue through +4. Limit premature reversal in incoming vertical velocity."""
    if len(packets) < K+1:
        return None
    a, b = packets[2], packets[4]
    if not (transit.proper(packets[0]) and transit.proper(b)):
        return None
    prefix = list(packets[:K+1])
    b = np.array(b, dtype=float)
    if transit.proper(a) and b[2] < 1.01:
        dz = 30.*(b[2]-a[2])
        # Secant to end velocity, with the same gravity and drag model as CL223.
        dv = (-9.81-.13*np.linalg.norm(b[3:])*dz)/60.
        if dz < -.5:
            b[5] = min(b[5], dz+dv+.16)
    prefix[4] = b
    f = np.array(forecast, dtype=float)
    if f.shape != (6,) or not np.isfinite(f).all() or not .2 < f[2] < .9:
        return None
    # Bound the old cue in the residual key even when it was far too slow.
    f[2] = min(f[2], .735)
    return transit.glimpse(f, prefix)


class Observation:
    """A single incoming optical record. Missing teachers supply no update."""
    def __init__(self, f):
        self.f = np.array(f, dtype=float)
        self.packets = []
        self.key = self.target = None

    def read(self, packet):
        if self.target is not None or len(self.packets) >= 46:
            return None
        self.packets.append(packet)
        if len(self.packets) == K+1:
            self.key = glimpse(self.f, self.packets)
            return self.key
        if len(self.packets) > K+1:
            self.target = transit.cam.measurement(self.packets)
        return None

    def teach(self, model):
        if self.target is None:
            return False
        return model.learn(self.key, self.target[1])


def weight(active, new):
    """Compare simultaneous positions, allowing for the incident flight during a timing shift."""
    delta = new-active
    at_plane = delta[:2]-.5*delta[2]*(new[[3, 5]]+active[[3, 5]])
    distance = np.linalg.norm(at_plane)
    return float(smooth(max((distance-.040)/.026, (abs(delta[2])-.020)/.017)))


def revise(bank, home, limits, ordinary, active, new, *, full=False, time_only=False):
    """At +4, return ordinary rates for the remaining reads, before withdrawal repayment.

    Pass the currently issued ordinary tape including its own +4 update. 'active'
    is the key for that tape. Both clocks are relative to the original cue.
    """
    if (new is None or not np.isfinite(new).all() or not .2 < new[2] < .75
            or not .76 < new[1] < 1.55 or abs(new[0]) > .55):
        return ordinary, 0.
    alpha = 1. if full else weight(active, new)
    if alpha <= 0.:
        return ordinary, 0.
    target = np.array(new)
    if time_only:
        target = active.copy()
        target[2] = new[2]
    ids, coef = motor.address(bank[0], target)
    code = coef @ bank[1][ids]
    clock = 60.*target[2]
    new_tape = motor.decode(code, clock, home, limits)
    revised = handover(ordinary, new_tape, clock+code[10])
    result = ordinary.copy()
    result[K:] = np.clip(result[K:]+alpha*(revised[K:]-result[K:]), -.8, .8)
    return result, alpha
