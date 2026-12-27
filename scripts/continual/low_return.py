"""CL1910. One phase update using earlier camera lows and the present shaft clock."""
from dataclasses import dataclass, field
import numpy as np
from . import shaft_clock as clock, arc_credit

ROLES = ("base", "carry", "latest", "frozen", "revision", "age", "fixed", "constant", "shift", "reverse")


@dataclass(frozen=True)
class Request:
    index: int
    at: float
    motor: float
    original: float
    age: float
    fitted: bool


def request(trace, views):
    """Read only through first eligible revision. Timestamps and shifts in seconds."""
    readings, first, ordinal = [], None, -1
    for t in trace:
        now = t["obs"]["now"]
        readings.append((now,t["encoder"]))
        if t["stopped"]:
            break
        if not t["choice"] or not t["started"]:
            continue
        ordinal += 1
        original = now+t["choice"]["originalH"]/30
        if first is None:
            first = original
        effect = t["effect"]
        if effect["n"] != 1 or not effect["request"] or effect["ratio"] is None:
            continue
        prefix = [v for v in views if v["gate"]["read"] <= now]
        if clock.cue.observe(prefix, readings) is None:
            return
        fit = clock.align(clock.centerline(prefix, readings))
        return Request(ordinal, now, first, original, fit["age"], fit["fitted"])


def observe(views, req):
    if req is not None:
        lows = arc_credit.lows(arc_credit.sight(views))
        if len(lows) >= 2:
            return float(np.clip(lows[1]*.001-(req.original+.040), -.10, .10))


@dataclass
class Memory:
    errors: list = field(default_factory=list)

    def update(self, views, req):
        lesson = observe(views, req)
        if lesson is not None:
            self.errors.append(lesson)
        return lesson

    def predict(self, req, constant, shift):
        if req is None:
            return {}
        if not self.errors:
            return {k:req.original for k in ROLES}
        mean = float(np.mean(self.errors))
        age = req.original + .040 - req.age
        return dict(base=req.original, carry=age+mean, latest=age+self.errors[-1],
                    frozen=age+self.errors[0], revision=req.original, age=age,
                    fixed=req.original+mean, constant=age+constant, shift=req.motor+shift,
                    reverse=age-mean)

    def shifts(self, req, constant, shift):
        if req is None or not self.errors:
            return dict.fromkeys(ROLES, 0.)
        values = self.predict(req, constant, shift)
        return {k:0. if k=="base" else float(np.clip(30*(t-req.motor),-1.,1.))
                for k,t in values.items()}
