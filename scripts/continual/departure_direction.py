"""CL1719. Streaming side-camera velocity stress bounds. Units are mm and seconds."""
from dataclasses import dataclass
from itertools import combinations, product
from math import isfinite, radians, tan

TILT = tan(radians(8.))


@dataclass(frozen=True)
class Mark:
    slot: int
    t: float
    read: float
    y: float
    z: float
    up: bool

    def __post_init__(self):
        if not all(map(isfinite, (self.t, self.read, self.y, self.z))) or self.t > self.read + 1.e-8:
            raise ValueError("Invalid or undelivered mark")


def cut(poly, a, b, c):
    """Clip a convex polygon against a*v+b*shear <= c."""
    out = []
    for p, q in zip(poly[-1:] + poly[:-1], poly, strict=True):
        left = a*p[0] + b*p[1] - c
        right = a*q[0] + b*q[1] - c
        # Retain zero-width intersections despite roundoff in prior clipping.
        if abs(left) < 1.e-10:
            left = 0.
        if abs(right) < 1.e-10:
            right = 0.
        if (left > 0.) != (right > 0.):
            w = left / (left - right)
            out.append((p[0] + w*(q[0]-p[0]), p[1] + w*(q[1]-p[1])))
        if right <= 0.:
            out.append(q)
    return out


def slopes(marks, even=False, tilt=TILT, eps=.003, pixels=2.):
    """Exact projection for pointwise independent timing and coordinate errors.

    Each possible intercept lies in intervals centered on y - v*t - shear*z
    with half-width pixels*(1+abs(shear)) + eps*abs(v). Pairwise overlap
    suffices in one dimension. The inequalities are linear in each quadrant.
    """
    if len(marks) < 2 or min(eps, tilt, pixels) < 0:
        raise ValueError("Need two marks and nonnegative tolerances")
    support = []
    for sv, sk in product((-1, 1), repeat=2):
        cap = 1.e6 * sv
        poly = [(0., 0.), (cap, 0.), (cap, sk*tilt), (0., sk*tilt)]
        for a, b in combinations(marks, 2):
            dt = .03328*(b.slot - a.slot) if even else b.t - a.t
            if dt <= 2 * eps:
                raise ValueError("Reordered or unresolved marks")
            dy, dz = b.y - a.y, b.z - a.z
            for sign in (-1, 1):
                poly = cut(poly, -sign*dt - 2*eps*sv, -sign*dz - 2*pixels*sk, 2*pixels - sign*dy)
            if not poly:
                break
        support.extend(v for v, _ in poly)
    if not support:
        return None
    if max(map(abs, support)) >= 1.e6:
        raise ValueError("Unbounded projection")
    return min(support), max(support)


def envelope(marks):
    results = [slopes(marks, even) for even in (False, True)]
    if any(r is None for r in results):
        return None
    values = [scale*x for r in results for x in r for scale in (.8, 1.2)]
    return min(values), max(values)


def decisions(stream):
    """Yield each decision when available. Stops after five delivered observations."""
    marks = []
    stable = False
    for p in stream:
        if not marks and not p.up:
            continue
        if marks and (p.slot <= marks[-1].slot or p.t <= marks[-1].t or p.read < marks[-1].read):
            raise ValueError("Out-of-order packet")
        if len(marks) >= 2 and p.t - marks[-1].t > .08500001:
            break
        marks.append(p)
        if len(marks) < 2:
            continue
        speed = (p.y - marks[0].y) / (p.t - marks[0].t)
        band = envelope(marks)
        event = dict(k=len(marks), slot=p.slot, start=marks[0].slot, read=p.read,
                     y0=marks[0].y, y1=p.y, speed=speed, band=band)
        if len(marks) in (2, 3):
            yield ("two" if len(marks) == 2 else "three"), event
        if band is None:
            break
        if not stable and (band[0] > 0 or band[1] < 0):
            stable = True
            yield "stable", dict(event, speed=sum(band)/2, floor=min(band, key=abs))
        if not p.up or len(marks) == 5:
            break
