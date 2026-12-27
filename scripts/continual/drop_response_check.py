"""CL1778. Passive vertical launch sensitivity from saved marks. No actor or simulator.

Distance in mm, time in ms, velocity in mm/ms (= m/s) except where labelled.
"""
from bisect import bisect_left
from dataclasses import dataclass
from itertools import combinations, pairwise
from math import isfinite, sqrt
from statistics import mean

G = .00981
TARGET = sqrt(2 * G * 45)
CLOCKS = ("stamp", "equal")
EPS = 1.e-10


@dataclass(frozen=True)
class Mark:
    stamp: float
    read: float
    gap: float | None      # held ball radii, positive above blade
    dx: float | None       # held radii, positive right
    height: float | None   # minus ball pixel y / held radius, fixed view only


def extra(speed, e=1.):
    """Extra vertical face speed in mm/s under a constant law at one impact."""
    if not isfinite(speed) or not 0 <= e <= 1:
        raise ValueError("Need a finite speed and passive restitution")
    return 1000 * max(0., TARGET-speed) / (1+e)


def lines(points, error):
    """Slope limits and the matching low/high intercept at each extreme."""
    pairs = [(s-t, z-y) for (t, y), (s, z) in combinations(points, 2)]
    lo = max((dy-2*error)/dt for dt, dy in pairs)
    hi = min((dy+2*error)/dt for dt, dy in pairs)
    if lo > hi + EPS:
        return None
    return ((lo, max(y-error-lo*t for t, y in points), min(y+error-lo*t for t, y in points)),
            (hi, max(y-error-hi*t for t, y in points), min(y+error-hi*t for t, y in points)))


def crossing_range(left, right, a, b):
    """Find times when the branch height intervals overlap. All slopes include gravity removed."""
    (u, p, _), (w, _, q) = left
    (v, _, r), (z, s, _) = right
    # For times after every left mark and before every right mark,
    # overlapping intervals require u*t+p <= v*t+r and z*t+s <= w*t+q.
    for k, c in ((u-v, r-p), (z-w, q-s)):
        if k > 0:
            b = min(b, c/k)
        elif k < 0:
            a = max(a, c/k)
        elif c < -EPS:
            return None
    return (min(a, b), b) if a <= b+EPS else None


def extreme(out, a, b, slope, u, intercept, error, upper):
    """Envelope of outgoing velocity at a continuous crossing time.

    Signed vertical errors give functions u + d_i/(t_i-t) - g*t and slope - g*t.
    The active function can change only where two terms intersect. Each smooth
    piece has at most one stationary point. Evaluate endpoints, intersections
    and stationary points, including the possible boundary at t == t_i.
    """
    curves = [(t, y+error-intercept-u*t) for t, y in out]
    times = {a, b}
    for t, d in curves:
        if d > 0:
            times.add(t-sqrt(d/G))
        if slope != u:
            times.add(t-d/(slope-u))
    for (t, d), (s, f) in combinations(curves, 2):
        if d != f:
            times.add((f*t-d*s)/(f-d))

    def bound(x):
        # If a mark coincides with the intersection it constrains height
        # alone. Feasibility of that height was checked in crossing_range.
        choices = [slope] + [u+d/(t-x) for t, d in curves if t > x+EPS]
        return (min if upper else max)(choices)-G*x

    return (max if upper else min)(bound(x) for x in times if a <= x <= b)


def launch(times, heights, error):
    """Outgoing speed over all compatible two-line fits, excluding the low sample."""
    if (len(times) != len(heights) or not isfinite(error) or error < 0
            or any(not isfinite(x) for x in (*times, *heights))
            or any(s <= t for t, s in pairwise(times))):
        raise ValueError("Need ordered finite observations and nonnegative tolerance")
    before = [(t, y+.5*G*t*t) for t, y in zip(times, heights) if t < 0]
    after = [(t, y+.5*G*t*t) for t, y in zip(times, heights) if t > 0]
    if min(len(before), len(after)) < 2:
        raise ValueError("Need at least two observations per side")
    left, right = lines(before, error), lines(after, error)
    if not left or not right:
        return None
    domain = crossing_range(left, right, max(-32., before[-1][0]), min(32., after[0][0]))
    if not domain:
        return None
    (u, p, _), (w, _, q) = left
    lo = extreme(after, *domain, right[0][0], w, q, -error, False)
    hi = extreme(after, *domain, right[1][0], u, p, error, True)
    if lo > hi+1.e-7:
        raise ArithmeticError("Inverted launch bounds")
    return dict(time=domain, lower=lo, upper=hi)


def point(times, heights):
    """Separate least squares lines, without tolerance or speed constraints."""
    def fit(side):
        pts = [(t, y+.5*G*t*t) for t, y in zip(times, heights) if side*t > 0.]
        center = mean(t for t, _ in pts)
        m = sum((t-center)*y for t, y in pts)/sum((t-center)**2 for t, _ in pts)
        return m, mean(y for _, y in pts)-m*center

    u, p = fit(-1)
    v, q = fit(1)
    if u >= v:
        return None
    t = (p-q)/(v-u)
    a = max(-32., max(s for s in times if s < 0))
    b = min(32., min(s for s in times if s > 0))
    if a <= t <= b and u < G*t < v:
        return dict(time=t, speed=v-G*t)
    return None


def second(marks):
    eligible = [(i, m.gap) for i, m in enumerate(marks)
                if m.read >= 0 and m.gap is not None and m.dx is not None]
    lows = [i for (_, a), (i, low), (_, b) in zip(eligible, eligible[1:], eligible[2:])
            if low < min(3.8, a, b)]
    return lows[1] if len(lows) >= 2 else None


def interpolated(lift, t):
    if not lift or not lift[0][0] <= t <= lift[-1][0]:
        return None
    i = bisect_left(lift, (t,))
    s, y = lift[i]
    if s == t:
        return y
    r, x = lift[i-1]
    return x+(y-x)*(t-r)/(s-r)


def profile(window, lift, clock, scales, error):
    """One clock and an envelope over compatible scales and motion estimates."""
    fixed = lift is None
    origin = window[3].stamp
    dt = [m.stamp-origin if clock == "stamp" else 33.28*(i-3) for i, m in enumerate(window)]
    found, central, tried = [], None, 0
    for age in ([None] if fixed else [10., 40., 70.]):
        if fixed:
            correction = [0.] * len(dt)
        else:
            times = [origin+t-age for t in dt]
            if any(t > m.read+EPS for m, t in zip(window, times)):
                continue
            correction = [interpolated(lift, t) for t in times]
            if None in correction:
                continue
        for scale in scales:
            y = [scale*(m.height if fixed else m.gap)+z for m, z in zip(window, correction)]
            tried += 1
            if scale == 20 and age in (None, 40.):
                central = point(dt, y)
            bounds = launch(dt, y, error)
            if bounds and bounds["upper"] > 0:
                found.append(dict(age=age, scale=scale, **bounds))
    return dict(tried=tried, point=central, fits=found)


def analyze(marks, lift=None, *, after=2, scales=(20.,), error=2.):
    """Offline reader. A fixed camera uses absolute ball height. Gaps need a lift trace."""
    j = second(marks)
    if j is None:
        return dict(status="no second low")
    low = marks[j]
    info = dict(stamp=low.stamp, dx=low.dx, beyond_disk=abs(low.dx)*20 > 76.)
    window = marks[max(0, j-3):j+after+1]
    if (len(window) != 4+after or any(not 0 < b.stamp-a.stamp <= 85. for a, b in pairwise(window))
            or any(m.gap is None or lift is None and m.height is None for m in window)):
        return dict(status="missing window", **info)
    fits = {c:profile(window, lift, c, scales, error) for c in CLOCKS}
    if not all(r["fits"] for r in fits.values()):
        return dict(status="unsupported clock" if any(r["fits"] for r in fits.values())
                    else "no compatible fit", profiles=fits, **info)
    lo = max(0., min(f["lower"] for r in fits.values() for f in r["fits"]))
    hi = max(f["upper"] for r in fits.values() for f in r["fits"])
    return dict(status="estimated", profiles=fits, lower=lo, upper=hi, extra_min=extra(hi),
                above_50=extra(hi) > 50., by_e={str(e): [extra(hi, e), extra(lo, e)]
                for e in (.46, .62, .84)}, **info)
