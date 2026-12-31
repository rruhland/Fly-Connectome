"""CL2035. Independent public timing observation and direct rate correction."""
from __future__ import annotations

import numpy as np

from . import edge_return, field_rates, pitch_field_timing as fit
from .field_session import TICK


def first_observation(history, nominal):
    """Fit one shift from chronological public records, ending with a measured read."""
    u = []
    zero = home = onset = None
    for obs, request, receipt in history:
        if not obs.valid or obs.hold or obs.resumed:
            return
        if zero is None:
            zero = np.array(obs.q[1:4])
            home = np.array(obs.ref[1:4])
        q = np.rint((np.array(obs.q[1:4])-zero)/TICK)
        ref = np.rint((np.array(obs.ref[1:4])-home)/TICK)
        if not np.array_equal(ref, u[-1] if u else np.zeros(3)):
            return
        if onset is not None:
            measured.append(q)
            if len(measured) == fit.N:
                x, d = fit.prediction(np.array(u), nominal)
                return fit.estimate(x[onset:], d[onset:], np.array(measured))
        if (request.ended or not receipt.valid or receipt.hold or receipt.resumed
                or receipt.ack is None or not obs.time <= receipt.ack <= obs.time+.05):
            return
        actual = np.rint((np.array(receipt.issued[1:4])-home)/TICK)
        if onset is None and request.enabled and (actual > ref).any():
            onset = len(u)
            measured = []
        u.append(actual)
    return None


class Frame(edge_return.Frame):
    """Preserve the lateral goal API and confirmed-rate bounds of CL1992."""
    def __init__(self, shift):
        super().__init__(1, "follow", "side")
        if not np.isfinite(shift) or abs(shift) > 1.:
            raise ValueError("Timing correction exceeds one read")
        self.shift = shift
        self.previous = np.zeros((1, 3))
        self.opening = np.ones((1, 3), dtype=bool)

    def rates(self, w, ref, rate, q, dq, gap, speed, goal, active):
        # At this point rate is the preceding *confirmed* increment.
        self.opening &= rate >= 0.
        goal = np.clip(goal, -29., 29.)
        delta = np.where(active[:, None], np.clip(.40*(goal-self.center), -4., 4.), 0.)
        x, v = self.center, self.last
        base = field_rates.rates(w, ref-x, rate-v, q-x, dq-v, gap, speed)
        positive = np.maximum(base, 0.)
        timing = np.where(self.opening, self.shift*(self.previous-positive), 0.)
        self.previous = np.where(active[:, None], positive, self.previous)
        raw = base+timing+delta
        step = field_rates.bound(raw, ref, rate)
        # As in CL1992, do not integrate a lateral displacement denied by braking.
        delta = np.clip(step-(raw-delta), np.minimum(delta, 0.), np.maximum(delta, 0.))
        self.center = x+delta
        self.last = delta
        return np.where(active[:, None], step, 0.)
