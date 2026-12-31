"""CL2067. A passive check on simulated blade responses using numeric Ready v3 copies.

The only observations for matching are measured pitch, stationary side reference,
side blade marks and clocks. No action, activation inference or ball scoring.
"""
from bisect import bisect_right, bisect_left
from cmath import exp
from dataclasses import dataclass
from math import degrees, tau

from . import field_receipts as reader

# CL1307 local vertical motion in mm per degree. CL2061 synthetic response bank.
PITCH = (-4.935510, -5.402941, -4.153562)
BENDS = (
    ((11.5, 2.6, .34), (23., 5.2, .12)),
    ((27., 4.6, .37), (43., 8., .07)),
    ((15., 3.3, .24), (31., 4., .22)),
    ((19.59, 4.826, .25), (35., 5., .08)),
)
MODES = tuple((complex(-d, w), g/w) for tool in BENDS for w, d, g in tool)
NAMES = ("A", "B", "C", "D", "rigid")
AGES = tuple(range(15, 81, 5))
SCALES = tuple(i/20 for i in range(16, 25))
SHUTTER = (-.013, -.0065, 0., .0065, .013)
CASES = tuple((name, age, scale) for age in AGES for name in NAMES for scale in SCALES)
RIGID = tuple(i for i, case in enumerate(CASES) if case[0] == "rigid")
DEFAULT = CASES.index(("rigid", 40, 1.))
TICK = tau/4096
LIMIT = 2.0
MARGIN = 0.5


class Trajectory:
    """Irregularly sampled, linear encoder segments with persistent bending.

    A speed change dv at t leaves displacement -gain/w * dv * exp(-d*s)
    * sin(w*s) at t+s. Carry the summed complex amplitude at each knot,
    including after motion ends. Never extrapolate an encoder sample.
    """
    def __init__(self):
        self.time = []
        self.z = []
        self.segments = []
        self.speed = 0.
        self.wave = [0j]*len(MODES)

    def append(self, time, z):
        if self.time:
            dt = time - self.time[-1]
            if not .016-1e-8 <= dt <= .055+1e-8:
                raise ValueError("Invalid active encoder interval")
            v = (z-self.z[-1])/dt
            wave = [a + (v-self.speed) for a in self.wave]
            self.segments.append((v, wave))
            self.speed = v
            self.wave = [a*exp(rate*dt) for a, (rate, _) in zip(wave, MODES)]
        self.time.append(time)
        self.z.append(z)

    def at(self, time):
        if len(self.time) < 2 or time < self.time[0]-1e-8 or time > self.time[-1]+1e-8:
            raise ValueError("Exposure outside measured motion")
        i = min(len(self.segments)-1, max(0, bisect_right(self.time, time)-1))
        dt = max(0., time-self.time[i])
        v, wave = self.segments[i]
        rigid = self.z[i]+dt*v
        y = [gain * (a*exp(rate*dt)).imag for a, (rate,gain) in zip(wave, MODES)]
        return [rigid-y[k]-y[k+1] for k in range(0, len(y), 2)] + [rigid]

    def predictions(self, stamp):
        for age in AGES:
            samples = [self.at(stamp-age*.001+delta) for delta in SHUTTER]
            yield [sum(col)/len(SHUTTER) for col in zip(*samples)]


@dataclass
class Measurement:
    errors: tuple
    frozen: float | None
    frames: int
    missing: int
    quiet_pairs: int
    shifted_pairs: int
    retained: int
    moved: tuple
    reasons: tuple

    def facts(self):
        return dict(missing=self.missing, compared=self.frames,
                    quiet_pairs=self.quiet_pairs, apparent_motion=self.shifted_pairs,
                    retained=self.retained, axes_moved=list(self.moved), reasons=list(self.reasons))


class Check:
    """Calculate all candidate errors as each read becomes available."""
    def __init__(self):
        self.path = Trajectory()
        self.marks = []
        self.errors = [0.]*len(CASES)
        self.frozen = 0.
        self.missing = 0

    def observe(self, t, pitch_deg, marks):
        """Pitch relative to the first active sample. Marks in apparent mm."""
        self.path.append(t, sum(a*b for a,b in zip(pitch_deg, PITCH, strict=True)))
        for stamp, y in marks:
            if stamp > t+1e-8:
                raise ValueError("Future mark")
            if stamp < self.path.time[0]+.093-1e-8:
                continue  # require the complete 80 ms age plus half-shutter
            if y is None:
                self.missing += 1
                continue
            self.marks.append((stamp, y))
            k = 0
            for age, values in zip(AGES, self.path.predictions(stamp), strict=True):
                if age == 40:
                    self.frozen += abs(sum(values[:4])/4-y)
                for value in values:
                    for scale in SCALES:
                        self.errors[k] += abs(scale*value-y)
                        k += 1

    def finish(self, reasons=(), *, quiet=(), retained=0, moved=(0,)*5):
        issues = list(reasons)
        n = len(self.marks)
        visible = [y for _,y in self.marks]
        if n < 8:
            issues.append("fewer than eight face marks")
        if not self.path.z or max(self.path.z)-min(self.path.z) < 5.:
            issues.append("insufficient pitch movement")
        if visible and max(visible)-min(visible) < 2.:
            issues.append("insufficient visible movement")
        errors = tuple(e/n for e in self.errors) if n else ()
        windows = []
        for (a, y), (b, z) in zip(self.marks, self.marks[1:]):
            # Cover the union of possible exposures with whole measured intervals.
            lo = bisect_right(self.path.time, a-.093)-1
            hi = bisect_left(self.path.time, b-.002)
            if (.020 <= b-a <= .065 and 0 <= lo < hi <= len(quiet)
                    and all(quiet[lo:hi])):
                windows.append(abs(z-y))
        return Measurement(errors, self.frozen/n if n else None, n, self.missing,
                           len(windows), sum(y >= 1. for y in windows), retained, tuple(moved),
                           tuple(dict.fromkeys(issues)))


def measure(attempt):
    """One strict parsed attempt, including eligible intervals before interruption."""
    loss = Check()
    reasons = list(attempt.reasons)
    previous = None
    quiet, moved = [], [0]*5
    retained = 0
    for step in attempt.steps:
        o, r = step.observation, step.receipt
        if not o.active:
            continue
        if not o.valid:
            reasons.append("invalid observation")
            break
        if previous is None:
            initial = o.q
        else:
            prev, ack = previous
            if not .016-1e-8 <= o.time-prev.time <= .055+1e-8:
                reasons.append("clock gap")
                break
            axes = [abs(a-b) >= .5*TICK for a,b in zip(o.q, prev.q)]
            quiet.append(ack.issued == prev.ref and not any(axes))
            if ack.retained:
                retained += 1
                moved = [a+b for a,b in zip(moved, axes)]
        pitch = [degrees(o.q[k]-initial[k]) for k in range(1,4)]
        marks = [(f.stamp, None if f.face is None else (o.blade[1]-f.face[1])*76/o.blade[2])
                 for f in o.frames]
        loss.observe(o.time, pitch, marks)
        if r is None:
            break
        if not r.valid:
            reasons.append("invalid receipt")
            break
        previous = o,r
    return loss.finish(reasons, quiet=quiet, retained=retained, moved=moved)


class Memory:
    """Equal weight per completed movement. No update from interrupted records."""
    def __init__(self):
        self.count = 0
        self.loss = [0.]*len(CASES)

    def add(self, m):
        if m.reasons:
            return
        self.loss = [a+b for a,b in zip(self.loss, m.errors, strict=True)]
        self.count += 1

    def best(self, rigid=False):
        if not self.count:
            return DEFAULT
        return min(RIGID if rigid else range(len(self.loss)), key=self.loss.__getitem__)

    def error(self, m, *, rigid=False):
        if not m.errors:
            return None
        if not self.count and not rigid:
            return m.frozen
        return m.errors[self.best(rigid)]

    def support(self):
        if not self.count:
            return dict(status="no usable movement", responses=[], hypotheses=0)
        lowest = min(self.loss)/self.count
        kept = [c for c,x in zip(CASES, self.loss) if x/self.count <= lowest+MARGIN]
        out = dict(best_error=round(lowest, 4), responses=[], hypotheses=0)
        if lowest > LIMIT:
            return dict(out, status="outside library")
        names = sorted(set(c[0] for c in kept))
        bounds = {}
        for name in names:
            ages = sorted({a for n,a,s in kept if n == name})
            scales = [[s for n,a,s in kept if n == name and a == age] for age in ages]
            bounds[name] = dict(age_ms=ages, scales_by_age=scales)
        return dict(out, status="ambiguous" if len(names)>1 else "single candidate",
                    responses=names, hypotheses=len(kept), ranges=bounds,
                    closest=list(CASES[self.best()]))


def evaluate(records):
    memory = Memory()
    offers = []
    for record in records:
        m = measure(reader.parse(record))
        row = m.facts()
        row.update(prior=memory.count, rigid=m.errors[DEFAULT] if m.errors else None,
                   rigid_fitted=memory.error(m, rigid=True), frozen=m.frozen,
                   carried=memory.error(m), eligible=not m.reasons)
        memory.add(m)
        row["after"] = memory.support()
        offers.append(row)
    return dict(offers=offers, updates=memory.count, support=memory.support())
