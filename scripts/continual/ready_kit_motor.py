"""Scalar CL1956/58 feedback and CL1963 carry for isolated Python replay.

Only the registered, available marks and earlier acknowledgments enter the
readout. No transport, score, scenario identity or simulation dependency.
"""
from dataclasses import dataclass
from math import exp, fsum, isfinite, sqrt, tau
from struct import iter_unpack

from .field_session import Proposal, Screen
from .field_vision import Observer

MOTORS = ("quick", "desk", "broad")
TICK = tau / 4096


def counts(after, before):
    return tuple(round((x-y)/TICK) for x, y in zip(after, before, strict=True))


def rates(weights, ref, rate, q, dq, height, speed):
    """CL1956 direct pitch feedback in nominal simulated encoder counts."""
    z = min(1.5, max(-1., (height-.065)/.10))
    v = min(1.5, max(-1.5, speed/1.4))
    fields = ref, rate, tuple(a-b for a, b in zip(ref, q)), dq
    means = [sum(a)/3 for a in fields]
    scales = 18., 5., 10., 5.
    common = [1., z, v, abs(v), max(z, 0.)*v]
    common.extend(m/s for m, s in zip(means, scales))
    steps = []
    for j in range(3):
        own = [(fields[k][j]-means[k])/scales[k] for k in range(3)]
        raw = fsum(x*w for x, w in zip(common+own, weights[j*12:(j+1)*12], strict=True))
        left, right = 34+ref[j], 34-ref[j]
        lo = max(-8, rate[j]-4, -min(left, (left+4)//2))
        hi = min(8, rate[j]+4, min(right, (right+4)//2))
        steps.append(min(hi, max(lo, round(raw))))
    return (0, *steps, 0)


class Playback:
    """One strict, observation-first shadow. A proposal never advances rate."""

    def __init__(self, weights):
        if len(weights) != 36 or not all(map(isfinite, weights)):
            raise ValueError("Invalid direct motor")
        self.weights = tuple(weights)
        self.vision, self.screen = Observer(), Screen()
        self.pending = self.expected = self.when = self.stop = None
        self.active = False
        self.rate = self.last_q = (0, 0, 0)

    def predict(self, obs):
        if self.pending is not None:
            raise ValueError("Missing receipt")
        if self.when is None:
            self.zero, self.home = obs.q, obs.ref
        elif not .016-1e-8 <= obs.time-self.when <= .055+1e-8:
            self.stop = self.stop or "feedback interrupted"
        if not obs.valid or obs.hold or obs.resumed or (self.expected is not None and
                any(abs(a-b) > .51*TICK for a, b in zip(self.expected, obs.ref, strict=True))):
            self.stop = self.stop or "feedback interrupted"
        self.when, self.pending = obs.time, obs.ref
        estimate = self.vision.observe(obs)
        cue, fresh = self.screen.read(obs.frames, obs.blade, estimate.stamp, obs.time)
        if self.active and cue is None:
            self.stop = self.stop or "expired"
        if fresh and not self.stop and estimate.engage:
            self.active = True
        ref = counts(obs.ref, self.home)[1:4]
        q = counts(obs.q, self.zero)[1:4]
        if self.active and (max(map(abs, ref)) > 34 or max(map(abs, self.rate)) > 8):
            self.stop = self.stop or "outside simulated practice"
        enabled = self.active and not self.stop
        change = (0.,)*5
        reason = self.stop or "waiting"
        if enabled:
            dq = tuple(a-b for a, b in zip(q, self.last_q))
            steps = rates(self.weights, ref, self.rate, q, dq, cue.height, cue.speed)
            change = tuple(x*TICK for x in steps)
            reason = "new exposure" if fresh else "recent exposure"
        self.last_q = q
        return Proposal(change, enabled, bool(self.stop), reason, cue,
                        estimate.engage, estimate.rebound), estimate.reason

    def accept(self, receipt):
        if self.pending is None:
            raise ValueError("Unexpected receipt")
        if (not receipt.valid or receipt.hold or receipt.resumed or receipt.ack is None
                or not self.when <= receipt.ack <= self.when+.050):
            self.stop = self.stop or "invalid or interrupted receipt"
        else:
            self.rate = counts(receipt.issued, self.pending)[1:4]
            self.expected = receipt.issued
        self.pending = None


def _ridge(columns, target):
    """Four by four positive definite normal equations with CL1963 ridge."""
    def dot(a, b):
        return fsum(x*y for x, y in zip(a, b, strict=True))

    table = [[dot(a, b)+(12. if i == j else 0.) for j, b in enumerate(columns)]+[dot(a, target)]
             for i, a in enumerate(columns)]
    for j, row in enumerate(table):
        table[j] = [x/row[j] for x in row]
        for i, other in enumerate(table):
            if i != j:
                table[i] = [x-other[j]*y for x, y in zip(other, table[j])]
    return [row[-1] for row in table]


def encode(samples):
    """CL1963 evidence from completed exchanges, in order, with pre-write ref."""
    if len(samples) < 9:
        return None
    samples = samples[:15]
    body = []
    for axis in range(1, 4):
        us = [obs.ref[axis]/TICK for obs, _ in samples]
        qs = [obs.q[axis]/TICK for obs, _ in samples]
        du = [b-a for a, b in zip(us, us[1:])]
        dq = [b-a for a, b in zip(qs, qs[1:])]
        columns = [[fsum(du[max(0, t-hi+1):max(0, t-lo+1)]) for t in range(len(du))]
                   for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 9))]
        body.extend(_ridge(columns, dq))
        body.append(sqrt(fsum(x*x for x in dq)/len(dq)))
    h = [cue.height for _, cue in samples]
    v = [cue.speed for _, cue in samples]
    first = min(range(min(7, len(h)-3)), key=h.__getitem__)
    recent, rise = h[first:first+7], v[first+1:first+4]
    return body+[max(recent), max(recent)-recent[0], fsum(recent)/len(recent)-recent[0],
                 max(rise), fsum(rise)/len(rise), sorted(v)[1], max(h[6:])]


@dataclass(frozen=True)
class Memory:
    """Only these values survive a drop. The three direct laws remain fixed."""
    count: int = 0
    belief: tuple = (0., 0., 0.)

    def choose(self):
        return max(range(3), key=self.belief.__getitem__) if self.count else 2


class Practice:
    """Immutable CL1963 experience, exported as little-endian binary64 rows."""

    def __init__(self, bank, scale):
        self.rows = tuple(iter_unpack("<69d", bank))
        self.scale = scale
        if (len(self.rows) != 750 or len(scale) != 3
                or not all(len(s) == 22 and all(isfinite(x) and x > 0 for x in s) for s in scale)
                or not all(all(map(isfinite, row)) for row in self.rows)):
            raise ValueError("Incompatible practice bank")

    def learn(self, memory, evidence):
        if evidence is None:
            return memory
        k = memory.choose()

        def distance(row):
            loss = [min(9., ((x-y)/s)**2) for x, y, s in
                    zip(row[22*k:22*(k+1)], evidence, self.scale[k], strict=True)]
            return .45*fsum(loss[:15])/15+.55*fsum(loss[15:])/7

        near = sorted((distance(row), i) for i, row in enumerate(self.rows))[:42]
        weights = [(exp(-3.5*(d-near[0][0])), self.rows[i][-3:]) for d, i in near]
        total = fsum(w for w, _ in weights)
        rate = .58 if memory.count else 1.
        signal = [fsum(w*y[j] for w, y in weights)/total for j in range(3)]
        belief = tuple(x+rate*(y-x) for x, y in zip(memory.belief, signal))
        return Memory(memory.count+1, belief)
