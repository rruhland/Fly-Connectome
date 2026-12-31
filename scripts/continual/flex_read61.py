"""CL2061. Public side mark and pitch inference only. Units mm, s and relative counts."""
from functools import lru_cache

import numpy as np

# Historical CL1938 prototypes (frequency rad/s, decay /s, gain). No room labels.
TOOLS = np.array([
    [[11.5, 2.6, .34], [23., 5.2, .12]],
    [[27., 4.6, .37], [43., 8., .07]],
    [[15., 3.3, .24], [31., 4., .22]],
    [[19.59, 4.826, .25], [35., 5., .08]],
])
# CL1307 local vertical tangent at Ready, converted from mm/degree to mm/count.
VERTICAL = np.array([-4.935510, -5.402941, -4.153562]) * 360. / 4096.
AGES = np.arange(20, 76, 5)
KNOTS = np.sort(np.r_[np.arange(1, 21) / 20, .21, .96])
RATE = 30.
SHUTTER = np.linspace(-.013, .013, 5)


def response(t):
    """Position from unit changes of vertical velocity starting t seconds ago.

    First four rows include deflection. The final row is rigid.
    """
    elapsed = np.maximum(0., np.asarray(t))
    out = np.broadcast_to(elapsed, (len(TOOLS)+1,) + elapsed.shape).copy()
    for row, tool in zip(out[:-1], TOOLS, strict=True):
        for w, d, gain in tool:
            row -= gain / w * np.exp(-d * elapsed) * np.sin(w * elapsed)
    return out


def _pitch(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all() or abs(a).max(initial=0) > 512:
        raise ValueError("expected three relative pitch displacements")
    return a


@lru_cache(maxsize=96)
def speed_basis(n):
    """Average speed on a fixed fine grid in each of the final two intervals."""
    time = np.r_[0., KNOTS, 1.+KNOTS]
    path = response((time[:, None] + n - 2 - np.arange(n)) / RATE)
    return np.diff(path, axis=1) * (RATE / np.diff(time))[None, :, None]


def speeds(v):
    """Rows are candidate tools, columns are fixed times after the current read."""
    dv = np.diff(v, prepend=0.)
    return speed_basis(len(v)) @ dv


def future(receipts, kernel):
    """Predict two velocity intervals from past and current receipts, next target held."""
    u = _pitch(receipts)
    table = np.asarray(kernel, dtype=float)
    if (len(u) < 1 or table.shape != (3, 3, 11) or not np.isfinite(table).all()
            or np.any(table[:, :, -1] != table[:1, :, -1])):
        raise ValueError("expected a valid past and step-response prior")
    delta = np.diff(u, prepend=0., axis=0)
    opening = np.minimum.accumulate(delta >= 0, axis=0)
    kind = np.where(delta <= 0., 0, np.where(opening, 2, 1))
    changes = np.diff(table, axis=2, prepend=0., append=table[:, :, -1:])
    # The last eleven increments alone can affect future movement. Earlier
    # increments may still affect selection of the opening branch.
    n = min(len(u), 11)
    ticks = np.arange(n-1, -1, -1)[:, None]
    return np.array([
        (delta[-n:] * changes[kind[-n:], np.arange(3), ticks+h]).sum(axis=0)
        for h in (0, 1)
    ])


def forecast(pitch, receipts, kernel):
    """Use public measurements through now, issued receipts through now. No deadline."""
    q = _pitch(pitch)
    if not len(q) or len(q) != len(receipts):
        raise ValueError("one measurement per receipt is required")
    travel = np.concatenate((np.diff(q, axis=0), future(receipts, kernel)))
    return speeds((travel @ VERTICAL) * RATE)


def errors(pitch, marks, radius):
    """Per-age, per-tool costs for a single completed eligible movement.

    Marks are (host stamp relative to initial reading, face y in px). Normalize
    by the observed stationary radius. All marks must already be available.
    """
    z = _pitch(pitch) @ VERTICAL
    if not len(z) or not len(marks):
        return None
    samples = np.asarray(marks, dtype=float)
    if (samples.ndim != 2 or samples.shape[1] != 2 or not np.isfinite(samples).all()
            or (np.diff(samples[:, 0]) <= 0).any()
            or samples[-1, 0] > (len(z)-1)/RATE + 1e-8
            or not np.isfinite(radius) or radius <= 0.):
        raise ValueError("missing, disordered or future measurement")
    m = samples[samples[:, 0] >= .09]
    if len(m) < 8 or np.ptp(z) < 5.:
        return None
    time = m[:, 0] - AGES[:, None] * .001
    # Combine the shutter samples before comparing each predicted displacement.
    dv = np.diff(np.diff(z) * RATE, prepend=0.)
    dt = time[:, :, None] - np.arange(len(dv)) / RATE
    pred = sum(response(dt+offset) @ dv for offset in SHUTTER) / len(SHUTTER)
    pred -= pred.mean(axis=2, keepdims=True)
    observed = (m[:, 1].mean() - m[:, 1]) * 76. / radius
    # A ridge on scale absorbs small magnification changes without allowing
    # an arbitrary scale on a nearly stationary trajectory.
    gain = (pred @ observed + 36.) / ((pred*pred).sum(axis=2) + 36.)
    residual = abs(gain[:, :, None] * pred - observed)
    clipped = np.minimum(residual, 1.5)
    return ((clipped * (2*residual-clipped)).sum(axis=2) + 36.*(gain-1.)**2)


class Evidence:
    """Accumulated, completed optical measurements. Lower cost is better."""
    def __init__(self):
        self.total = np.zeros((len(TOOLS)+1, len(AGES)))
        self.samples = 0

    def add(self, cost):
        if cost is None:
            return
        if np.shape(cost) != self.total.shape or not np.isfinite(cost).all():
            raise ValueError("invalid evidence")
        self.total += cost
        self.samples += 1

    def weights(self, age_ms=None):
        x = self.total[:-1]
        if age_ms is not None:
            ix, = np.flatnonzero(AGES == age_ms)
            x = x[:, ix:ix+1]
        prob = np.exp(-.5 * (x - x.min())).sum(axis=1)
        return prob/prob.sum()

    def delays(self):
        if not self.samples:
            return None
        return [int(AGES[x.argmin()]) for x in (self.total[-1], self.total[:-1].min(axis=0))]
