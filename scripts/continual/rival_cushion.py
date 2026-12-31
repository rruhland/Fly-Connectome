"""CL2016. Limit rapid changes in the lift itself after a public rim warning."""
import numpy as np

from . import rival_floor_live as live
from .rival_floor import gap, support

ROLES = ("average", "lead", "lag", "linger", "soft")


class Lift:
    def __init__(self, optical, limits, previous, role):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.warning = live.hold.controller(optical, limits, previous, "rim")
        self.step, self.lo, self.hi = np.asarray(limits)[:, :5]
        self.previous = np.array(previous[:5])
        self.started = False
        self.value = self.rate = 0.
        self.offset = np.zeros(5)
        self.recent = np.zeros(3)

    def issue(self, q, ref, requested):
        q, ref, requested = (np.asarray(v)[:5] for v in (q, ref, requested))
        change = q-self.previous
        self.previous = q.copy()
        if not self.started:
            if np.array_equal(self.warning.issue(q, ref, requested), requested):
                return requested
            self.started = True
        future = np.clip(ref-self.offset+self.step*requested, self.lo, self.hi)
        pose = self.warning.body.pose(np.array([future, ref-self.offset, q, q+change]))
        wanted, old, actual, projected = gap(pose, self.warning.shift)
        descent = max(0., actual-projected)
        urgency = .68*support(.007-projected+descent)
        rise = support(.007-wanted)
        if self.role != "average":
            lead = .47*np.clip(old-wanted, 0., .014)
            if self.role == "lead":
                rise = support(.007-wanted+lead)
            else:
                # Large separation means the low target overstates arm descent.
                lag = max(0., actual-wanted-.024)
                penalty = .94*lag if self.role != "soft" else 1.32*lag
                rise = support(.006-wanted+lead-penalty)
                if self.role == "soft":
                    urgency *= np.clip(1.-lag/.032, .22, 1.)
        desired = min(.052, rise+min(.012, urgency))
        retreat = -.0025 if self.role == "linger" and wanted < .013 else -.007
        rate = np.clip(desired-self.value, retreat, .013)
        self.rate += np.clip(rate-self.rate, -.006, .006)
        self.value = np.clip(self.value+self.rate, 0., .052)
        self.recent[1:] = self.recent[:-1]
        self.recent[0] = self.value
        height = self.recent @ np.array([.40, .40, .20])
        if height == 0. and not self.offset.any():
            return requested
        target = np.clip(future+np.array([0., -1.65, -1.90, -1.06, 0.])*height, self.lo, self.hi)
        u = np.clip((target-ref)/self.step, -.8, .8)
        self.offset = np.clip(ref+self.step*u, self.lo, self.hi)-future
        self.offset[abs(self.offset) < 1.e-12] = 0.
        return u
