"""Timestamped response for inter-attempt practice. No simulator, device, or scoring."""
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from statistics import median

from .body_mirror import Curve, sub, values, ZERO
from .ready_kit_motor import counts

PERIOD = 1. / 30
MODES = ("table", "calibrated", "static", "cold", "wrong", "earlier", "fixed")


@dataclass(frozen=True)
class Pathway:
    """Measured pitch counts, targets *after* each receipt, seconds."""
    sampled: tuple
    positions: tuple
    acknowledged: tuple
    issued: tuple

    def __post_init__(self):
        t = self.sampled
        if not (len(t) == len(self.positions) == len(self.issued)+1 ==
                len(self.acknowledged)+1 and len(t) >= 2 and all(map(isfinite, t)) and
                all(a <= s <= b and 0. < b-a < .090
                    for a, s, b in zip(t[:-1], self.acknowledged, t[1:], strict=True))):
            raise ValueError("require consecutive observations around each accepted target")
        for x in (*self.positions, *self.issued):
            values(x)
        if any(self.positions[0]):
            raise ValueError("require offsets from initial measured position")


def observations(attempt):
    """Accept only complete active paths. The terminal observation carries no target."""
    if not attempt.eligible:
        return
    reads = [s for s in attempt.steps if s.receipt and (s.receipt.wrote or s.receipt.retained)]
    if not reads:
        return
    last = attempt.steps[-1]
    if last.receipt is None:
        reads.append(last)
    if len(reads) < 2:
        return
    zero = reads[0].observation
    return Pathway(tuple(s.observation.time for s in reads),
                   tuple(counts(s.observation.q, zero.q)[1:4] for s in reads),
                   tuple(s.receipt.ack for s in reads[:-1]),
                   tuple(counts(s.receipt.issued, zero.ref)[1:4] for s in reads[:-1]))


class Mirror:
    """A fitted motor is held fixed during a whole prediction test."""
    def __init__(self, prior):
        self.response = Curve(prior, split=True)
        self.delay = .007602
        self.updates = 0

    def measure(self, tape, *, learn, wrong=False):
        # Evaluate the model on the actual receipt path. It may not benefit
        # from partial refitting until the next attempt. Forecast one nominal
        # sample ahead even if the future interval will turn out to differ.
        pending = deepcopy(self.response)
        issues, delays, prediction = [], [], []
        last = ZERO
        for i, (ack, ref) in enumerate(zip(tape.acknowledged, tape.issued, strict=True)):
            t = tape.sampled[i]
            issued = sub(ref, last)
            if any(issued):
                delays.append(ack-t)
            # Wrong association uses only older local times and no next value.
            issues.append((ack-PERIOD if wrong else ack, issued))
            prediction.append(self.response.predict(issues, max(ack, t+PERIOD)))
            pending.observe(issues, tape.sampled[i+1], tape.positions[i+1])
            last = ref
        if learn and delays:
            self.response = pending
            self.delay = .25*self.delay+.75*median(delays)
            self.updates += 1
        return prediction

    def kernels(self, shift=0.):
        """Sample current response on the 30 Hz virtual field's relative grid."""
        if not isfinite(shift):
            raise ValueError("non-finite response phase")
        times = [max(0., (1+j+shift)*PERIOD-self.delay) for j in range(10)]+[1.]
        def curve(s):
            path = [(0., (s,)*3)]
            rows = [self.response.predict(path, t) for t in times]
            return [tuple(s*a for a in axis) for axis in zip(*rows, strict=True)]
        recovery = curve(1.)
        return [curve(-1.), recovery, recovery]


def install(model, delta):
    """Only a fitted vector crosses from practice. The active readout is unchanged."""
    if len(delta) != 36 or not all(map(isfinite, delta)):
        raise ValueError("require 36 rate corrections")
    return dict(model, prior=[x+float(y) for x, y in zip(model["prior"], delta, strict=True)])
