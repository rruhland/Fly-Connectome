"""CL1664. An activation-time forecast from a single accepted side image.

Everything here is passive. Time is in host milliseconds relative to activation.
Masks and activation are supplied by the reader. No gaps or permissions are filled.
"""
from dataclasses import dataclass
from math import isfinite, sqrt

G = 9.81
FIXED = (100., 350.)
TICK = 1000/30


@dataclass(frozen=True)
class Position:
    stamp: float
    read: float
    gap: float | None
    kept: bool

    def __post_init__(self):
        if not all(map(isfinite, (self.stamp, self.read))) or self.stamp > self.read+1.e-6:
            raise ValueError('Unreceived exposure')
        if self.kept and self.gap is None or self.gap is not None and not isfinite(self.gap):
            raise ValueError('Invalid position')


def times(first, extra=None):
    """Apparent low stamps from a falling point and one ballistic return."""
    if not first.kept or first.read != 0:
        raise ValueError('Need accepted activation position')
    elapsed = .065
    if extra is not None:
        if not extra.kept or not 0 < extra.read <= 50 or extra.stamp <= first.stamp:
            raise ValueError('Invalid follow-up')
        dt = (extra.stamp-first.stamp)*.001
        # Average downward speed is the speed half way through this interval.
        elapsed = max(0., .020*(first.gap-extra.gap)/(dt*G) - dt/2)
    incoming = sqrt(elapsed**2 + 2*.020*max(0., first.gap-2.)/G)
    arrival = first.stamp + 1000*(incoming-elapsed)
    return arrival, arrival + 1000*2*.55*incoming


def opening(positions):
    """Only inspect the initial batch. An empty or unusable batch abstains."""
    initial = None
    for p in positions:
        if p.read > 0:
            break
        if p.read == 0 and p.kept:
            initial = p
    return initial


def followup(positions):
    """Last retained mark in the first subsequent batch, if available by 50 ms."""
    at = None
    result = None
    for p in positions:
        if p.read <= 0:
            continue
        if p.read > 50 or at is not None and p.read != at:
            break
        at = p.read
        if p.kept:
            result = p
    return result


def labels(positions, *, accepted=True):
    """Retrospective measurements only. Require a later higher gap for each low."""
    points = [p for p in positions if p.read >= 0 and p.gap is not None and (not accepted or p.kept)]
    lows = [b.stamp for a,b,c in zip(points, points[1:], points[2:])
            if b.gap < min(a.gap, c.gap, 3.8)]
    return tuple((lows + [None, None])[:2])


class Clock:
    """Separate running errors per landmark, across completed attempts."""
    def __init__(self):
        self.count = [0,0]
        self.total = [0.,0.]
        self.error = [0.,0.]
        self.pair_error = [0.,0.]
        self.pair_count = [0,0]

    def predict(self, first, extra=None):
        initial = times(first)
        pair = times(first, extra)
        out = []
        for i,n in enumerate(self.count):
            d = self.error[i]/max(1,n)
            e = d if extra is None else self.pair_error[i]/max(1,self.pair_count[i])
            out.append(dict(fixed=FIXED[i], frozen=initial[i], carry=initial[i]+d,
                            wrong=initial[i]-d, mean=self.total[i]/n if n else FIXED[i],
                            pair=pair[i], updated=pair[i]+e))
        return out

    def finish(self, first, extra, positions):
        """Only accepted, confirmed labels can influence the next attempt."""
        initial = times(first)
        pair = times(first, extra)
        for i,y in enumerate(labels(positions)):
            if y is not None:
                self.count[i] += 1
                self.total[i] += y
                self.error[i] += y-initial[i]
                if extra is not None:
                    self.pair_count[i] += 1
                    self.pair_error[i] += y-pair[i]
