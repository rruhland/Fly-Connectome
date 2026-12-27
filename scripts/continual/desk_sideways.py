"""CL1768. Passive forecasts in held radii and host milliseconds. No actuator interface."""
from dataclasses import dataclass, field
from math import isfinite, radians, tan
from statistics import mean

from . import desk_rise as eyes, grant_clock
from .desk_pace import crossing

STAGES = ("grant", "step", "rise", "two", "decline")
MODES = ("learn", "position", "motion", "frozen", "mean", "hold", "zero", "bias", "reverse")
SHEAR = tan(radians(8))


@dataclass(frozen=True)
class Cue:
    read: float
    arrival: float
    x: float
    u: float
    factor: float
    g: float
    dg: float
    slots: tuple

    @property
    def lead(self):
        return self.arrival - self.read - 40.

    def radius(self, coef):
        """Worst change of prediction from current x errors at fixed times, gaps, history."""
        a, b = coef
        c = b*self.factor
        return .10*(abs(a+c)+abs(c)) + SHEAR*abs(a*self.g+c*self.dg)


def cue(series, marks, arrival):
    first, last = marks[0], marks[-1]
    if not all(p.kept for p in marks) or first.read < 0 or first.read > last.read:
        raise ValueError("Need an ordered retained prefix")
    if len(marks) > 1 and first.stamp >= last.stamp:
        raise ValueError("Need separated measurements")
    f = (arrival-last.stamp)/(last.stamp-first.stamp) if len(marks) > 1 else 0.
    x = series.x[last.slot]
    return Cue(last.read, arrival, x, f*(x-series.x[first.slot]), f, last.gap,
               last.gap-first.gap, tuple(p.slot for p in marks))


def observe(series):
    """Prefix-only events. Arrival estimates never use a measured second low."""
    points = list(eyes.observations(series.frames))
    if not points or points[0].read != 0:
        return {}
    first = [p for p in points if p.read == 0][-1]
    at = grant_clock.Position(first.stamp, 0, first.gap, True)
    found = {"grant": cue(series, [first], grant_clock.times(at)[1])}
    following = [p for p in points if 0 < p.read <= 50.]
    if following:
        q = [p for p in following if p.read == following[0].read][-1]
        extra = grant_clock.Position(q.stamp, q.read, q.gap, True)
        found["step"] = cue(series, [first, q], grant_clock.times(at, extra)[1])

    for j, (a, low, up) in enumerate(zip(points, points[1:], points[2:])):
        if low.gap < min(3.8, a.gap, up.gap):
            break
    else:
        return found
    if up.stamp-low.stamp > 85.:
        return found
    arc = [low, up]
    found["rise"] = cue(series, arc, low.stamp+250.)
    for p in points[j+3:]:
        if p.stamp-arc[-1].stamp > 85.:
            break
        arc.append(p)
        declining = p.gap < arc[-2].gap
        if len(arc) == 3 or declining:
            try:
                time = crossing([m.stamp for m in arc], [m.gap for m in arc], low.gap, 20.)
            except ValueError:  # no descending crossing
                if declining:
                    break
                continue
            result = cue(series, arc, time)
            if len(arc) == 3:
                found["two"] = result
            if declining:
                found["decline"] = result
                break
    return found


def endpoint(series, retained):
    """Post-event label. Strictly separate raw diagnostic labels from learning."""
    lows = eyes.labels(series.frames, retained)
    if len(lows) < 2:
        return None
    (a, _), (b, confirmation) = lows
    first, second = [x for x, p in zip(series.x, series.frames, strict=True) if p.stamp in (a,b)]
    return dict(first=a, stamp=b, confirm=confirmation, y=second, drift=second-first,
                accepted=retained)


@dataclass
class Memory:
    history: list = field(default_factory=list)

    def learn(self, observation, target):
        if not target or not observation or target["stamp"] <= observation.read:
            return
        if not target["accepted"] or target["confirm"] < target["stamp"]:
            raise ValueError("Need a confirmed, retained label")
        self.history.append((observation.x, observation.u, target["y"]))

    def predict(self, observation):
        c = observation
        n = len(self.history)
        x, u, y = map(mean, zip(*self.history)) if n else (0., 0., 0.)
        a, b, d, e, f = 4., 0., 4., 4., 4.
        for i, j, z in self.history:
            p, q = i-x, j-u
            a += p*p
            b += p*q
            d += q*q
            e += p*(z-y)
            f += q*(z-y)
        determinant = a*d-b*b
        coef = ((d*e-b*f)/determinant, (a*f-b*e)/determinant)
        dx, du = c.x-x, c.u-u
        shift = coef[0]*dx+coef[1]*du
        values = dict(learn=y+shift, position=y+e/a*dx, motion=y+f/d*du,
                      frozen=c.x+c.u, mean=y, hold=c.x, zero=0., bias=y+dx+du, reverse=y-shift)
        assert tuple(values) == MODES and all(map(isfinite, values.values()))
        radius = c.radius(coef)
        return dict(n=n, read=c.read, arrival=c.arrival, lead=c.lead, slots=c.slots, coef=coef,
                    x=c.x, u=c.u, range=radius, stable=abs(y+shift)>radius, values=values)


def stream(cases):
    """Finish an offer before incorporating its accepted label."""
    memory = {key: Memory() for key in STAGES}
    for order, (name, series) in enumerate(cases):
        cues = observe(series)
        predictions = {k: memory[k].predict(v) for k, v in cues.items()}
        choice = next((k for k in STAGES[2:] if k in predictions and predictions[k]["stable"]
                       and predictions[k]["lead"] >= 100.), None)
        if choice:
            predictions["select"] = predictions[choice]
        kept = endpoint(series, True)
        for k, v in cues.items():
            memory[k].learn(v, kept)
        yield dict(key=name, order=order, stage=predictions, choice=choice, kept=kept,
                   raw=endpoint(series, False))
