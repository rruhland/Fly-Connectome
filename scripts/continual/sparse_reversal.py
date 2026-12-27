"""CL1738. Passive analysis of a completed Ready drop. Times in seconds, lengths in nominal mm."""
from dataclasses import dataclass
from math import atan, degrees, hypot, sqrt
from statistics import median

if __package__:
    from . import ready_optical_check as base
else:
    import ready_optical_check as base


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def remove(x, axis, gain):
    return [u-gain*v for u, v in zip(x, axis, strict=True)]


def center(x):
    avg = sum(x)/len(x)
    return [v-avg for v in x]


def hinge(t, width=.008):
    """Mean positive part in a symmetric box exposure of half-width width."""
    if t <= -width:
        return 0.
    if t >= width:
        return t
    return (t+width)**2/(4*width)


def project(t, at):
    """Remove a constant, time and an integrated unit velocity jump."""
    b = center(t)
    c = center([hinge(v-at) for v in t])
    norm = dot(b, b)
    if norm < 1.e-8:
        raise ValueError("Indistinct timestamps")
    f = dot(b, c)/norm
    d = remove(c, b, f)
    scale = dot(d, d)
    if scale < 1.e-8:
        raise ValueError("Unresolved velocity change")

    def residual(x):
        raw = center(x)
        linear = dot(b, raw)/norm
        jump = dot(d, raw)/scale
        before = linear-f*jump
        return remove(remove(raw, b, linear), d, jump), before, before+jump

    return residual


@dataclass(frozen=True)
class Fit:
    at: float
    vertical: float
    horizontal: float
    mixing: float
    support: float
    vx: float
    vy: float

    def speed(self, k):
        return (self.vx-k*self.vy)/hypot(1., k)

    def limits(self, rms):
        dk = rms/self.support
        low, high = self.mixing-dk, self.mixing+dk
        values = [self.speed(low), self.speed(high)]
        if self.vx and low <= -self.vy/self.vx <= high:
            values.append(self.speed(-self.vy/self.vx))
        return (min(values), max(values)), (-degrees(atan(high)), -degrees(atan(low)))


def solution(t, x, y, turn):
    """A single candidate jump time. Fit a shared vertical acceleration with a weak prior."""
    if not t[1]+.005 <= turn <= t[-2]-.005:
        return None
    residual = project(t, turn)
    a, vx0, vx1 = residual(x)
    b, vy0, vy1 = residual(y)
    d, w0, w1 = residual([.5*(v-turn)**2 for v in t])
    weight = (1.5/1500.)**2
    g = (dot(b, d)+9810.*weight)/(dot(d, d)+weight)
    if not (6000 < g < 13000 and 700 < vy0-w0*g < 3500 and -2500 < vy1-w1*g < -350):
        return None
    den = dot(b, b)
    if den < len(t)*4.:
        return None
    k = dot(a, b)/den
    v, h = remove(b, d, g), remove(a, b, k)
    vertical = (dot(v, v)+weight*(g-9810.)**2)/len(t)
    return Fit(turn, vertical, dot(h,h)/len(t), k, sqrt(den/len(t)), vx1, vy1)


def models(t, x, y):
    """Profile plausible times around the observed low, before inspecting horizontal sign."""
    if len(t) < 6 or any(not .005 < b-a <= .11 for a, b in zip(t, t[1:])):
        return []
    solutions = [p for j in range(-54, 55, 2) if (p := solution(t,x,y,j*.001))]
    if not solutions:
        return []
    solutions.sort(key=lambda p: p.vertical)
    first = solutions[0]
    near = [s for s in solutions if s.vertical <= first.vertical+1.5**2]
    if first.vertical > 4.5**2 or first.horizontal > 1.8**2 or abs(first.mixing) > .40:
        return []
    return near


def lock(frames, survey):
    su, sv, size = survey
    for i in range(len(frames)-2):
        held = frames[i:i+3]
        if held[-1].read >= 0:
            break
        if any(q.t-p.t > .110 for p,q in zip(held, held[1:])):
            continue
        if any(not p.ball or not p.face or abs(p.ball[0]-p.face[0]) >= .75*size
               or hypot(p.face[0]-su,p.face[1]-sv) > max(.12*size,10.) for p in held):
            continue
        r = median(p.ball[2] for p in held)
        if not .12*size < r < .50*size:
            continue
        if max(base.span([p.ball[j] for p in held]) for j in (0,1)) >= .22*r:
            continue
        y = median(p.ball[1] for p in held)
        if sv-y <= 4*r:
            continue
        views = [p.angle for p in held if p.angle is not None]
        face = median(views) if len(views)==3 and base.span(views)<=2. else None
        return i, y, r, face
    return None


def near_turn(points, y, radius, face):
    j = next((i for i, p in enumerate(points) if p.ball[1] > y+.30*radius), None)
    if j is None or j < 3 or not -.28 <= points[j].t <= .24:
        return None
    peaks = [i for i in range(j, len(points)-1)
             if points[i].ball[1]>max(points[i-1].ball[1], points[i+1].ball[1], y+.52*(face-y))]
    if not peaks:
        return None
    k = peaks[0]
    low = points[k]
    if not -.08 <= low.t <= .40:
        return None
    stop = peaks[1] if len(peaks)>1 else len(points)
    used = [p for p in points[j-1:stop] if p.t <= low.t+.325]
    if len(used) < 6 or k-j+1 < 2 or len(used)-(k-j+1) < 3:
        return None
    if min(p.ball[1] for p in points[k+1:stop]) > low.ball[1]-radius:
        return None
    return used, low.t


def range_of(bounds):
    return [min(a for a,b in bounds), max(b for a,b in bounds)]


def flag(value, limits, threshold, strict=False):
    if value is None or limits is None or abs(value)<threshold:
        return 0
    boundary = threshold if strict else 0.
    if value>0 and limits[0]>boundary:
        return 1
    if value<0 and limits[1]<-boundary:
        return -1
    return 0


def inspect(record, tolerance=.5):
    frames, survey = base.parse(record)
    held = lock(frames, survey)
    if not held:
        return dict(reason="No stable three-frame table reference")
    i, y, radius, angle = held
    points = [p for p in frames[i:] if p.ball and .45*radius < p.ball[2] < 2.1*radius]
    observed = near_turn(points, y, radius, survey[1])
    if not observed:
        return dict(reason="Missing supported fall and rebound")
    rows, pivot = observed
    x, z = [[20.*(p.ball[j]-survey[j])/radius for p in rows] for j in range(2)]
    fits = models([p.t-pivot for p in rows], x, z)
    if not fits:
        return dict(reason="Too few distinct measurements or inconsistent trajectory")
    best = fits[0]
    speeds, angles = zip(*(s.limits(tolerance) for s in fits))
    low, high = range_of(angles)
    gravity = -degrees(atan(best.mixing))
    bounds = None if angle is None else [angle-high, angle-low]
    drift = best.speed(best.mixing)
    tilt = None if angle is None else angle-gravity
    return dict(n=len(rows), times=len(fits), drift=drift, drift_band=range_of(speeds),
                tilt=tilt, tilt_band=bounds, gravity=gravity, no_rotation=best.vx,
                signal=best.support, rms_x=sqrt(best.horizontal), rms_y=sqrt(best.vertical),
                drift_flag=flag(drift, range_of(speeds), 40.),
                tilt_flag=flag(tilt, bounds, 1.))
