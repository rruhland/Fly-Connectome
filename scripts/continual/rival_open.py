"""CL2024. One earlier optical cue on a far lateral first offer."""
import numpy as np

from . import arrival_clock, intercept_memory, posture_reserve

ROLES = ("stock", "late", "front", "rear")
OPTIONS = (1., False, 0., -.05)


class Onset:
    def __init__(self):
        self.consecutive = 0

    def update(self, packet):
        if packet is None or packet[4] >= -.85:
            self.consecutive = 0
            return None
        self.consecutive += 1
        if self.consecutive < 5 or not 0. < packet[1] <= .90:
            return None
        try:
            f = arrival_clock.flight(packet)[0]
        except ValueError:
            return None
        if abs(f[0]) >= .30 and .90 <= f[1] <= 1.16 and .42 <= f[2] <= .67:
            return f
        return None


def code(wide, ordinary, home, f, ref, role):
    if role == "rear":
        ids, w = intercept_memory.address(ordinary[0], f)
        z = w @ ordinary[1][ids]
        z[:5] += home
        z[10] += f[2] * 60.
        return z
    if role in ("front", "late"):
        return wide.read(f, ref, *OPTIONS)
    raise ValueError(role)


def commands(z, ref, limits):
    return posture_reserve.approach(z, ref, limits, lag=1.5)
