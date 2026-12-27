"""CL1864. Transfer historical read coverage to completed simulation records."""
from dataclasses import dataclass
from math import inf

from . import arc_balance as sensor

METHODS = ("full", "gaps", "end", "both", "extra")


@dataclass(frozen=True)
class Delivery:
    read: float
    frame: float
    ball: bool
    face: bool


def cover(detections, onset, pattern, method):
    if method not in METHODS:
        raise ValueError("Unknown intervention")
    if not pattern or any(a.read>b.read for a,b in zip(pattern,pattern[1:])):
        raise ValueError("Need ordered mask")
    if onset is None or method=="full":
        return detections
    last = pattern[-1].read
    until = {"gaps":inf, "extra":last+500.}.get(method,last)
    output = []
    for d in detections:
        gate = d["gate"]
        time = 1000*(gate["read"]-onset)
        if time>until+1.e-7:
            continue
        if time<0 or time>last+1.e-7 or method=="end":
            output.append(d)
            continue
        age = (gate["read"]-gate["stamp"])*1000
        near = min(pattern,key=lambda r:(abs(r.read-time),abs((r.read-r.frame)-age)))
        output.append(dict(d, ball=d["ball"] if near.ball else None, face=d["face"] if near.face else None))
    return output


def prediction(detections, readings):
    # The encoder record remains available. Only the side evidence changes.
    return sensor.credit(sensor.observe(detections,readings))
