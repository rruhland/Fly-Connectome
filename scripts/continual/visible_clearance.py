"""CL1853. Public side measurements and memory of earlier completed releases."""
from dataclasses import dataclass
from math import isfinite
from statistics import median

import numpy as np

THRESHOLD = 87.2
MASKS = tuple(f"missing{i}" for i in range(4))
METHODS = ("peak", "passive", "frame", "fixed", "shift", *MASKS)
ROLES = ("landing", "governed", "peak", "available", "reverse", "recent", *METHODS[1:])


@dataclass(frozen=True)
class Mark:
    stamp: float
    read: float
    ball: float | None
    face: float | None


def observe(detections):
    """Express downward image coordinates in units of the held ball radius."""
    held = []
    for d in detections:
        if d["gate"]["verified"]:
            start = d["gate"]["read"]
            break
        if len(held) < 5:
            if d["ball"] and d["face"]:
                held.append(d["ball"][2])
            else:
                held.clear()
    else:
        return []
    if len(held) < 5 or median(held) <= 0:
        return []
    scale = median(held)
    def y(d, k):
        return d[k][1]/scale if d[k] else None
    return [Mark(1000*(d["gate"]["stamp"]-start), 1000*(d["gate"]["read"]-start),
                 y(d, "ball"), y(d, "face"))
            for d in detections if d["gate"]["read"] >= start]


def vertex(left, peak, right):
    """Equal-spacing interpolation from frame order alone."""
    curvature = 2*peak-left-right
    if curvature <= 0 or peak < max(left, right):
        raise ValueError("Need a local maximum")
    return peak+(right-left)**2/(8*curvature)


def measure(marks, shift=False, mask=None):
    if any(p.read < p.stamp for p in marks) or any(
            a.stamp >= b.stamp or a.read > b.read for a, b in zip(marks, marks[1:])):
        raise ValueError("Unordered or unavailable observations")
    points = []
    for i, a in enumerate(marks):
        index = i+int(shift)
        if i % 4 == mask or index >= len(marks):
            continue
        face = marks[index].face
        if a.ball is not None and face is not None:
            gap = face-a.ball
            if not isfinite(gap):
                raise ValueError("Invalid vertical gap")
            points.append((i, gap))
    out = dict(first=None, second=None, top=None, confirmed=None,
               passive=None, peak=None, frame=None, fixed=None)
    def mm(radii):
        return radii*20.-26.
    if points:
        out["fixed"] = mm(min(points, key=lambda x: abs(marks[x[0]].stamp-433.))[1])
    y = [v for _, v in points]
    first = second = None
    for i in range(1, len(y)-1):
        a, b, c = y[i-1:i+2]
        if second is None:
            if b < min(a, c, 3.8):
                if first is None:
                    first = i
                    out["first"] = points[i][0]
                elif i >= first+3:
                    second = i
                    out["second"] = points[i][0]
                    out["passive"] = mm(max(y[first+1:second]))
        elif b > max(a, c):
            out.update(top=points[i][0], confirmed=points[i+1][0],
                       frame=mm(b), peak=mm(vertex(a, b, c)))
            break
    return out


def readings(marks):
    data = measure(marks)
    data["shift"] = measure(marks, shift=True)["peak"]
    for k, name in enumerate(MASKS):
        data[name] = measure(marks, mask=k)["peak"]
    return data


def ready(response, origin):
    z = np.asarray([response, origin], float)
    if z.shape != (2, 3) or not np.isfinite(z).all():
        raise ValueError("Expected pitch responses and positions")
    return z/np.array([[.10], [5.]])


def choose(role, key, bank):
    if role not in ROLES:
        raise ValueError("Unknown comparison")
    if role in ("governed", "landing"):
        return role, None
    for j in reversed(range(len(bank))):
        before, lesson = bank[j]
        if role != "recent" and np.max(np.mean((before-key)**2, axis=1)) > 1:
            continue
        value = lesson[role if role in METHODS else "peak"]
        if value is None:
            continue
        use = role == "available" or (value >= THRESHOLD) != (role == "reverse")
        return "governed" if use else "landing", j
    return "landing", None
