"""Scalar CL1992 evidence and CL1981 curve. No scores, weights fitted here or I/O."""
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from math import exp, hypot

from .ready_kit_motor import counts

ZERO = (0., 0., 0.)
SITES = tuple(product((.55, .63, .71, .79), (0., .047), (-1., .05, 1.10)))


def clip(x, lo, hi):
    return min(hi, max(lo, x))


def total(values):
    # NumPy sums short rows in order. Python's sum changed in 3.12.
    value = 0.
    for item in values:
        value += item
    return value


def dot(left, right):
    return total(a*b for a, b in zip(left, right, strict=True))


def _line(t, y):
    tm, ym = total(t)/3., total(y)/3.
    centered = [x-tm for x in t]
    slope = dot(centered, y)/max(1.e-7, dot(centered, centered))
    error = total((z-ym-slope*x)**2 for x, z in zip(centered, y))/3.
    return slope, ym-slope*tm, error


def _turn(points):
    """Two 3-exposure fits around a shutter-spanning sample, in seconds and m."""
    time, ball, face = zip(*points)
    t = [x-time[3] for x in time]
    if any(not .010 <= b-a <= .079 for a, b in zip(t, t[1:])):
        return None
    y = [h+4.905*x*x for h, x in zip(ball, t)]
    u, p, err1 = _line(t[:3], y[:3])
    v, q, err2 = _line(t[4:], y[4:])
    delta = (p-q)/max(v-u, .15)
    dt = clip(delta, -.045, .045)
    lower, upper = u-9.81*dt, v-9.81*dt
    a, b = t[2], t[4]
    left = (face[3]-face[2])/-a
    right = (face[4]-face[3])/b
    curve = (right-left)/(b-a)
    slope = left-curve*a
    lift = slope+2.*curve*dt
    gap = p+u*dt-4.905*dt**2-(face[3]+dt*(slope+dt*curve))
    incoming = lift-lower
    ratio = (upper-lift)/max(incoming, .1)
    residual = (err1+err2)/.0035**2
    mismatch = ((gap-.022)/.010)**2
    uncertainty = ((left-right)/.38)**2+(dt/.022)**2
    weight = 1./(1.+.35*residual+.6*mismatch+.25*uncertainty)
    if (abs(delta) <= .85*(b if dt > 0. else -a) and lower < -.30 and upper > .18
            and .48 < incoming < 3.2 and .12 < ratio < 1.5
            and -.006 < gap < .055 and weight > .08):
        return incoming, ratio, weight, time[3]+dt, lift, upper


def _supported(points, when, first):
    nearby = [(t-when, y) for t, y, _ in points if abs(t-when) <= .044]
    if not nearby:
        return False
    low, floor = min(nearby, key=lambda p: p[1])
    before = [y-floor for t, y, _ in points if -.140 <= t-when <= min(-.020, low-.020)]
    after = [y-floor for t, y, _ in points if max(.020, low+.020) <= t-when <= .140]
    for heights, minimum in ((before, .025 if first else .011), (after, .018 if first else .010)):
        if not heights or max(heights) < minimum:
            return False
        if first and sum(h >= .5*minimum for h in heights) < 2:
            return False
    return True


def guarded(points):
    """CL1992 rejects the whole reading if the earliest turn lacks support."""
    candidates = [_turn(points[i:i+7]) for i in range(len(points)-6)]
    scores = [0., *(r[2] if r else 0. for r in candidates), 0.]
    arcs, previous = [], -float("inf")
    for j, arc in enumerate(candidates, 1):
        if not arc or not scores[j-1] < arc[2] >= scores[j+1] or arc[3] <= previous+.090:
            continue
        previous = arc[3]
        if _supported(points, previous, not arcs):
            arcs.append(arc)
        elif not arcs:
            return ()
        else:
            arcs.append((0.,)*6)
        if len(arcs) == 3:
            break
    return tuple(arcs)


def _subtract_product(x, a, b):
    """Fused subtraction, also on Python versions without math.fma."""
    return float(Fraction(x)-Fraction(a)*Fraction(b))


def _solve(a, b):
    """Small ridge systems solved by elimination with partial pivoting."""
    n = len(a)
    rows = [[*x, y] for x, y in zip(a, b, strict=True)]
    for j in range(n):
        i = max(range(j, n), key=lambda k: abs(rows[k][j]))
        rows[i], rows[j] = rows[j], rows[i]
        column = rows[j]
        for other in rows[j+1:]:
            scale = other[j]*(1./column[j])
            for k in range(j+1, n):
                other[k] -= scale*column[k]
            other[-1] = _subtract_product(other[-1], scale, column[-1])
    result = [0.]*n
    for i in reversed(range(n)):
        x = rows[i][-1]
        for j in reversed(range(i+1, n)):
            x = _subtract_product(x, rows[i][j], result[j])
        result[i] = x/rows[i][i]
    return result


def _ridge(columns, target):
    normal = [[dot(a, b)+(12. if i == j else 0.) for j, b in enumerate(columns)]
              for i, a in enumerate(columns)]
    return _solve(normal, [dot(x, target) for x in columns])


def _response(ref, q):
    """Ridge on differences of confirmed reference and measured pre-write q."""
    lag = []
    for j in range(3):
        du = [b[j]-a[j] for a, b in zip(ref, ref[1:])]
        dq = [b[j]-a[j] for a, b in zip(q, q[1:])]
        columns = [[sum(du[max(0, t-hi+1):max(0, t-lo+1)]) for t in range(len(du))]
                   for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 9))]
        lag.append(dot(_ridge(columns, dq), (2., 1., -1., -.5)))
    return tuple(lag)


@dataclass
class Trace:
    """One offer. Record only real measurements, including through held targets."""
    points: list = field(default_factory=list)
    q: list = field(default_factory=list)
    ref: list = field(default_factory=list)
    enabled: int = 0

    def observe(self, obs, proposal, receipt):
        if proposal.ended or self.enabled >= 21:
            return
        if not hasattr(self, "initial"):
            self.initial = obs
        if proposal.enabled:
            self.enabled += 1
            # A proposed engagement can precede the recorded one. Only
            # confirmed active targets can start a body response interval.
            if self.enabled <= 15 and receipt.valid and (receipt.wrote or receipt.retained):
                self.ref.append(counts(obs.ref, self.initial.ref)[1:4])
                self.q.append(counts(obs.q, self.initial.q)[1:4])
        scale = .076/obs.blade[2]
        for frame in obs.frames:
            if frame.ball is None or frame.face is None:
                continue
            ball = (obs.blade[1]-frame.ball[1])*scale
            face = (obs.blade[1]-frame.face[1])*scale
            if -.03 < ball-face < .33:
                self.points.append((frame.stamp, ball, face))
        if not self.enabled:
            self.points = self.points[-7:]

    def evidence(self):
        arcs = guarded(self.points[:28]) if self.enabled else ()
        if not arcs:
            return (), None
        return arcs, _response(self.ref, self.q) if len(self.q) >= 9 else None


@dataclass(frozen=True)
class Curve:
    """Only sufficient statistics of admitted, completed records cross offers."""
    matrix: tuple = ZERO  # upper triangle
    rhs: tuple = (0., 0.)
    body: tuple = (0., 0.)
    count: int = 0

    def update(self, arcs, lag):
        if not arcs:
            return self
        a = b = c = d = e = 0.
        for i, (speed, ratio, quality, *_) in enumerate(arcs[:2]):
            w = quality*(1. if i == 0 else .60)
            x = (1.90-speed)/.60
            y = clip(ratio-.65+(.003 if i == 0 else -.009), -.29, .29)
            a, b, c = a+w, b+w*x, c+w*(x*x)
            d, e = d+w*y, e+w*x*y
        body = self.body
        if lag is not None and hypot(*lag) > 1.e-6:
            timing = .7*clip((lag[0]-.22)/.40, -1.6, 1.6)+.3*clip((lag[2]-.42)/.27, -1.6, 1.6)
            body = .74*body[0]+timing, .74*body[1]+1.
        matrix = tuple(.74*u+v for u, v in zip(self.matrix, (a, b, c)))
        rhs = tuple(.74*u+v for u, v in zip(self.rhs, (d, e)))
        return Curve(matrix, rhs, body, self.count+1)

    def estimate(self):
        a, b, c = self.matrix
        mass = a+.07*self.body[1]
        a, c = a+.045, c+.22
        d, e = self.rhs
        level, slope = _solve(((a, b), (b, c)), (d, e))
        level = .65+clip(level, -.23, .23)
        slope = clip(slope, -.15, .15)
        return level, slope, self.body[0]/max(self.body[1], 1.e-10), 1.-exp(-2.2*mass)

    def weights(self, model):
        *values, trust = self.estimate()
        scores = [-.5*sum(((x-m)/s)**2 for x, m, s in zip(values, site, (.032, .022, .52)))
                  for site in SITES]
        maximum = max(scores)
        p = [exp(v-maximum) for v in scores]
        total = sum(p)
        features = [trust*x/total for x in p]
        columns = zip(*model["gains"], strict=True)
        return tuple(base+dot(features, col) for base, col in zip(model["prior"], columns, strict=True))
