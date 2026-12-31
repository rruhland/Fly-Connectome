"""CL2010. Keep a vertical constraint while the rim reverses near the edge."""
import numpy as np

from . import rival_floor as first

ROLES = ("rim", "held", "observed")


def controller(model, limits, previous, role):
    if role in first.ROLES:
        return first.Cushion(model, limits, previous, role)
    if role not in ROLES:
        raise ValueError(role)
    # Retain support up to one additional disk radius beyond the edge.
    expanded = model[0], model[1]+[0., .076, 0.]
    if role == "rim":
        return first.Cushion(expanded, limits, previous, "shared")
    return Hold(expanded, limits, previous, role == "observed")


class Hold(first.Cushion):
    def __init__(self, expanded, limits, previous, feedback):
        super().__init__(expanded, limits, previous, "shared")
        self.feedback = feedback

    def issue(self, q, ref, requested):
        q, ref, requested = (np.asarray(v)[:5] for v in (q, ref, requested))
        original = ref-self.offset
        future = np.clip(original+self.step*requested, self.lo, self.hi)
        changed = q-self.previous
        self.previous = q.copy()
        gap, next_gap, current, projected = first.gap(
            self.body.pose(np.array([original, future, q, q+changed])), self.shift)
        fall = np.clip(gap-next_gap, 0., .018)
        target = first.support(.009-next_gap+.55*fall, .014)
        if self.feedback:
            speed = max(0., current-projected)
            target += min(.009, .4*first.support(.008-projected+speed, .012))
        # Limit relaxation until there is room on the original path.
        retreat = -.002 if next_gap < .008 else -.006
        rate = np.clip(target-self.lift, retreat, .014)
        self.velocity += np.clip(rate-self.velocity, -.005, .005)
        self.lift = np.clip(self.lift+self.velocity, 0., .060)
        if self.lift == 0. and not self.offset.any():
            return requested
        place = np.clip(future+self.lift*np.array([0., -1.65, -1.90, -1.06, 0.]), self.lo, self.hi)
        u = np.clip((place-ref)/self.step, -.8, .8)
        self.offset = np.clip(ref+self.step*u, self.lo, self.hi)-future
        self.offset[abs(self.offset) < 1.e-12] = 0.
        return u
