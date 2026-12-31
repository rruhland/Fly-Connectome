"""CL1992. Require two visible changes either side of the first turn."""
import numpy as np
from . import edge_return_guard as public


def enough(time, ball, when):
    if not public.support(time,ball,when):
        return False
    t = np.asarray(time, dtype=float) - when
    y = np.asarray(ball, dtype=float)
    near = np.flatnonzero(abs(t) <= .044)
    i = near[np.argmin(y[near])]
    before = (t >= -.140) & (t <= min(-.020, t[i]-.020))
    after = (t <= .140) & (t >= max(.020, t[i]+.020))
    def moved(pick, minimum):
        x = y[pick]-y[i]
        return np.any(x>=minimum) and np.count_nonzero(x>=.5*minimum)>=2
    return bool(moved(before,.025) and moved(after,.018))


def filter_record(source, points):
    supported = public.guard(source,points)
    if supported is None:
        return None
    x = np.asarray(points[:public.speed_curve.READS],dtype=float)
    return supported if enough(x[:,0],x[:,1],source.arcs[0][3]) else None


class Trace(public.speed_curve.Trace):
    def reading(self):
        return filter_record(super().reading(),self.points)
