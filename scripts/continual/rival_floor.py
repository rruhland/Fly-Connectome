"""CL2010. Lift a descending reference before the optically estimated rim touches."""
import numpy as np

ROLES = ("reference", "measured", "shared")


def gap(poses, shift):
    """Conservative disk support to the upper plane and the near table edge."""
    y, z = (poses[:, :3]+shift)[:, 1:3].T
    n = np.clip(abs(poses[:, 4:6]), 0., 1.)
    reach = .076*np.sqrt(1.-n*n)+.006*n
    return np.maximum(z-.76-reach[:, 1], -1.37-y-reach[:, 0])


def support(depth, width=.011):
    """Integrate a linear transition from no correction to the upward slide."""
    if depth <= -width:
        return 0.
    if depth >= width:
        return float(depth)
    return float((depth+width)**2/(4.*width))


class Cushion:
    def __init__(self, model, limits, previous, role):
        if role not in ROLES:
            raise ValueError(role)
        self.body, self.shift = model
        self.step, self.lo, self.hi = np.array(limits)[:, :5]
        self.previous = np.array(previous[:5])
        self.role = role
        self.offset = np.zeros(5)
        self.lift = 0.
        self.velocity = 0.

    def issue(self, q, ref, requested):
        q, ref, requested = (np.asarray(v)[:5] for v in (q, ref, requested))
        future = np.clip(ref-self.offset+self.step*requested, self.lo, self.hi)
        d = q-self.previous
        self.previous = q.copy()
        wanted, actual, next_gap = gap(self.body.pose(np.array([future, q, q+d])), self.shift)
        height = support(.007-wanted)
        if self.role != "reference":
            descent = max(0., actual-next_gap)
            height += min(.012, .68*support(.007-next_gap+descent))
        height = min(height, .052)
        if self.role == "shared":
            target = np.clip(height-self.lift, -.007, .013)
            self.velocity += np.clip(target-self.velocity, -.006, .006)
            height = np.clip(self.lift+self.velocity, 0., .052)
            direction = np.array([0., -1.65, -1.90, -1.06, 0.])
        else:
            direction = np.array([0., -2.07, -2.30, 0., 0.])
        self.lift = height
        if height == 0. and not self.offset.any():
            return requested
        target = np.clip(future+direction*height, self.lo, self.hi)
        u = np.clip((target-ref)/self.step, -.8, .8)
        self.offset = np.clip(ref+self.step*u, self.lo, self.hi)-future
        self.offset[abs(self.offset) < 1.e-12] = 0.
        return u
