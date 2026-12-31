"""CL1992. Require observed ball motion before learning from an optical turn."""
from dataclasses import replace

import numpy as np
from . import speed_curve


def support(time, ball, when):
    """Check a local image minimum without gravity or a moving face reference."""
    t = np.asarray(time, dtype=float) - when
    y = np.asarray(ball, dtype=float)
    if (t.ndim != 1 or y.shape != t.shape or not np.isfinite(t).all()
            or not np.isfinite(y).all() or np.any(np.diff(t) <= 0)):
        return False
    near = np.flatnonzero(abs(t) <= .044)
    if not len(near):
        return False
    i = near[np.argmin(y[near])]
    before = (t >= -.140) & (t <= min(-.020, t[i]-.020))
    after = (t <= .140) & (t >= max(.020, t[i]+.020))
    return bool(np.any(before & (y >= y[i]+.011)) and np.any(after & (y >= y[i]+.010)))


def guard(source, points):
    """Omit a suspect record with its body reading. Preserve candidate order."""
    if source is None or not source.arcs[0][2]:
        return None
    x = np.asarray(points[:speed_curve.READS], dtype=float)
    if x.ndim != 2 or x.shape[1] != 3:
        return None
    arcs = []
    for a in source.arcs:
        accepted = a[2] and support(x[:, 0], x[:, 1], a[3])
        if not accepted and not arcs:
            return None
        arcs.append(a if accepted else (0.,)*6)
    return replace(source, arcs=tuple(arcs))


class Trace(speed_curve.Trace):
    def reading(self):
        return guard(super().reading(), self.points)
