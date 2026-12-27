"""CL1845. Local camera consistency diagnostic, independent of the arm and simulator."""
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import mean

GRAVITY = 9.81 / .020  # held side radii / s²
CONTACT_GAP = .026 / .020


@dataclass(frozen=True)
class Frame:
    """Received side mark and optional gripper mark. Seconds, side radii, wrist pixels."""

    t: float
    read: float
    x: float
    gap: float
    wt: float | None = None
    y: float | None = None
    radius: float | None = None
    repeated: bool = False

    def __post_init__(self):
        if not all(map(isfinite, (self.t, self.read, self.x, self.gap))) or self.t > self.read:
            raise ValueError('Unusable side observation')
        if (self.wt, self.y, self.radius) != (None, None, None):
            if not all(v is not None and isfinite(v) for v in (self.wt, self.y, self.radius)):
                raise ValueError('Incomplete gripper observation')
            if self.radius <= 0 or self.wt > self.read:
                raise ValueError('Unusable gripper observation')


def height(a, b, t):
    """Ballistic chord through two measured gaps, assuming locally uniform face travel."""
    return (b.gap + (t - b.t) * (b.gap - a.gap) / (b.t - a.t)
            - .5 * GRAVITY * (t - a.t) * (t - b.t))


def horizontal(a, b, t):
    return b.x + (t - b.t) * (b.x - a.x) / (b.t - a.t)


def crossing(a, b):
    if not a.gap > b.gap >= CONTACT_GAP:
        return None
    v = (b.gap - a.gap) / (b.t - a.t) - .5 * GRAVITY * (b.t - a.t)
    dt = (v + sqrt(v*v + 2 * GRAVITY * (b.gap - CONTACT_GAP))) / GRAVITY
    return b.t + dt if dt <= .085 else None


def usable_wrist(frames):
    return all(not f.repeated and f.wt is not None and f.read - f.wt <= .065
               and abs(f.wt - f.t) < .035 and 9 < f.radius < 55 for f in frames) and all(
        a.wt < b.wt for a, b in zip(frames, frames[1:]))


@dataclass(frozen=True)
class Lookup:
    gap: float
    y: float
    first_radius: float
    last_radius: float
    slope: float

    def predict(self, mark, *, fixed=False, slope=None):
        if fixed:
            return self.gap + (self.y - mark.y) / self.last_radius
        gain = self.slope if slope is None else slope
        return self.gap + (self.y - mark.y) * gain * self.first_radius / mark.radius


def learn(a, b, when):
    """Only incoming observations supply the projective slope."""
    if not usable_wrist((a, b)) or b.y - a.y < .5 * max(a.radius, b.radius):
        return None
    previous, last = height(a, b, when(a)), height(a, b, when(b))
    if previous <= last:
        return None
    return Lookup(last, b.y, a.radius, b.radius, (previous - last) / (b.y - a.y))


def measure(frames, *, offset=0., simultaneous=False, swap=None):
    """Report residuals at the fourth read. Clock error affects comparison only."""
    a, b, c, d = frames
    if any(u.read > v.read or not .015 <= v.t-u.t <= .085 for u, v in zip(frames, frames[1:])):
        raise ValueError('Discontinuous camera record')
    result = dict(horizontal=None, side=None, fixed=None, learned=None,
                  exchanged=None, slope=None, crossing=None)
    t = crossing(a, b)
    if t is not None:
        result.update(horizontal=horizontal(c, d, t) - horizontal(a, b, t),
                      side=height(c, d, t) - CONTACT_GAP, crossing=t)

    def when(f):
        return f.t if simultaneous else f.wt + offset

    estimate = learn(a, b, when)
    if estimate is None:
        return result
    result['slope'] = estimate.slope
    if not usable_wrist(frames):
        return result
    for mode, options in (('fixed', dict(fixed=True)), ('learned', {}), ('exchanged', dict(slope=swap))):
        if mode == 'exchanged' and swap is None:
            continue
        result[mode] = mean(height(c, d, when(f)) - estimate.predict(f, **options) for f in (c, d))
    return result


def consistent(result, mode):
    return all(value is not None and abs(value) < .5 for value in (result['horizontal'], result[mode]))


def speed(a, b, t):
    """Time derivative of the ballistic chord."""
    return (b.gap - a.gap) / (b.t - a.t) - GRAVITY * (t - (a.t+b.t)/2)


def meeting(frames):
    """Apparent intersection of two gap arcs. Does not imply physical contact."""
    a, b, c, d = frames
    change = speed(c, d, b.t) - speed(a, b, b.t)
    if abs(change) < 1.e-9:
        return None
    dt = (b.gap - height(c, d, b.t)) / change
    return dict(gap=height(a, b, b.t+dt), from_inner_ms=1000*dt, between=b.t <= b.t+dt <= c.t)


def clock_margin(frames):
    """First consistency boundary under a common wrist clock shift, same observations."""
    values = measure(frames)
    if not consistent(values, 'learned'):
        return None
    a, b, c, d = frames
    # Both side arcs have the same curvature. Their difference is affine in any
    # common shift, as is the incoming height difference used for the slope.
    slope_rate = GRAVITY * (b.wt-a.wt) / (b.y-a.y)
    rate = mean(speed(c, d, p.wt) - speed(a, b, b.wt)
                - slope_rate * (b.y-p.y) * a.radius / p.radius for p in (c, d))
    slope_limit = values['slope'] / slope_rate
    limit = (.5-abs(values['learned'])) / abs(rate) if rate else float('inf')
    return dict(radii_per_ms=rate / 1000, margin_ms=1000 * min(slope_limit, limit),
                boundary='slope' if slope_limit < limit else 'residual')
