"""Offline CL2073 and CL2039 learning. Numeric observations -> proposal -> actual receipt.

One Session per stable recording series. Keep an independent reference when
testing a simulated preparation. Never substitute its proposed next offset for
an observed target. No model selection, score, device, or filesystem interface.
"""
from dataclasses import dataclass, replace
from math import isfinite, tanh

from . import field_receipts as reader
from . import ready_edge as base, ready_edge_replay as audit
from .ready_edge_memory import Curve, Trace, clip, dot, total, guarded, _ridge


def response(ref, q):
    """Preserve the two-lane sum of the original four-bin lag projection.

    The direct rates brake with a floor. Changing even the final bit of this
    projection can change that floor on a later offer.
    """
    result = []
    for j in range(3):
        du = [b[j]-a[j] for a, b in zip(ref, ref[1:])]
        dq = [b[j]-a[j] for a, b in zip(q, q[1:])]
        columns = [[sum(du[max(0, t-hi+1):max(0, t-lo+1)]) for t in range(len(du))]
                   for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 9))]
        a, b, c, d = _ridge(columns, dq)
        result.append((2*a-c)+(b-.5*d))
    return tuple(result)


def observed_offset(ref, neutral):
    """Recover CL2073's shared offset from a pre-offer reference pair only."""
    change = base.counts(ref, neutral)
    level = change[2]
    if (len(change) != 5 or abs(level) > 16 or change != (0, 0, level, level, 0)
            or any(abs(x-y-n*base.TICK) > reader.EPS
                   for x, y, n in zip(ref, neutral, change, strict=True))):
        raise ValueError("Unrecognized held reference")
    return level


def rate_weights(params, weights, ref, rate, q, dq, cue):
    """CL2039 unconditional feedback. The optional timing feature is always zero."""
    inputs = ((cue.height-.065)/.10, cue.speed/1.4, total(rate)/3./6.,
              total(base._subtract(ref, q))/3./12., total(dq)/3./5.)
    x = [clip(v, -1.8, 1.8) for v in inputs]
    hidden = [tanh(dot(params[k:k+5], x)) for k in range(4, 24, 5)]
    result = list(weights)
    for j in range(3):
        i = 24+4*j
        result[12*j] += dot(params[i:i+4], hidden)
    return result


class Player(base.Player):
    """One offer, retaining the earlier actual-receipt correction on each axis."""
    def __init__(self, model, memory, offset):
        super().__init__(model, memory)
        self.offset = (0, offset, offset)
        self.params = model["rate"]
        if len(self.params) != 48 or not all(map(isfinite, self.params)):
            raise ValueError("Invalid acquired readout")

    def _infer(self, ref, q, dq, cue):
        old = self.weights
        self.weights = rate_weights(self.params, old, ref, self.rate, q, dq, cue)
        try:
            movement = super()._infer(ref, q, dq, cue)
        finally:
            self.weights = old
        # The inherited shift remembers the inner step. If this absolute
        # braking envelope alters it, the receipt cancels its extra shift.
        inner = self.shift[0]
        step = [base._bound(a, b+c, d) for a, b, c, d in
                zip(inner, ref, self.offset, self.rate, strict=True)]
        return (movement[0], *(x*base.TICK for x in step), movement[-1])


def deflection(marks, when):
    """CL2073 slopes in the registered side view around the guarded first turn."""
    def slope(lo, hi):
        points = [(t-when, x) for t, x in marks if lo < t-when < hi]
        if len(points) < 2 or points[-1][0]-points[0][0] < .023:
            return None
        times, x = zip(*points)
        mean = total(times)/len(times)
        v = [t-mean for t in times]
        return dot(x, v)/dot(v, v)

    before, after = slope(-.139, -.016), slope(.016, .134)
    if before is not None and after is not None and abs(before) < 1. and abs(after) < 1.5:
        return before, after


@dataclass(frozen=True)
class Stance:
    count: int = 0
    incoming: float = 0.
    residual: float = 0.

    @property
    def bias(self):
        return self.residual/(.35+self.count)

    def propose(self, model, *, reverse=False):
        state = (1., (-1 if reverse else 1)*self.bias/.18, self.incoming/(2.+self.count)/.10)
        return round(clip(dot(model["readout"], state), -16., 16.))

    def update(self, incoming, residual):
        return Stance(self.count+1, self.incoming+clip(incoming, -.3, .3),
                      self.residual+clip(residual, -.45, .45))


@dataclass(frozen=True)
class Memory:
    curve: Curve = Curve()
    stage: Stance = Stance()
    first_curve: Curve = Curve()
    first_stage: Stance = Stance()

    def proposals(self, model):
        return dict(carry=self.stage.propose(model), frozen=Stance().propose(model),
                    first=self.first_stage.propose(model), opposite=self.stage.propose(model, reverse=True))


@dataclass
class Review:
    attempt: reader.Attempt
    proposals: dict
    reasons: list
    before: Memory
    after: Memory
    observed: int
    velocity: tuple | None
    error: float | None
    arcs: tuple
    lag: tuple | None
    player: Player

    def report(self, model):
        a = self.attempt
        p = self.proposals
        carry = p["carry"]
        active = [i for i, x in enumerate(carry) if x.enabled]
        valid = [i for i in active if a.steps[i].observation.active and a.steps[i].receipt.valid]
        diffs = {k: audit._diff(carry, p[k]) for k in ("first", "frozen")}
        earliest = diffs["frozen"][0] if diffs["frozen"] else None
        contrast = audit._contrast(self, carry, p["frozen"], earliest) if earliest is not None else None
        if contrast and not a.steps[earliest].observation.active:
            contrast["measured_next"] = None
        issue = [i for i in valid if audit._pitch(carry[i]) !=
                 base.counts(a.steps[i].receipt.issued, a.steps[i].observation.ref)[1:4]]
        retained = [(o, b) for o, r, b in a.transitions() if r.retained]
        errors = None
        if self.error is not None:
            z = self.before
            errors = {k: round(1000*abs(self.error-v), 4) for k, v in (
                ("carry", z.stage.bias), ("first", z.first_stage.bias),
                ("frozen", 0.), ("opposite", -z.stage.bias))}
        return dict(reads=len(carry), active=len(active), overlap=len(valid),
                    active_idle=sum(not a.steps[i].observation.active for i in active),
                    first_enabled=active[0]+1 if active else None,
                    first_logged=next((i+1 for i, s in enumerate(a.steps) if s.observation.active), None),
                    logged_intervals=sum(1 for _ in a.transitions()),
                    retained_intervals=len(retained),
                    moved_after_retained=sum(any(base.counts(b.q, a.q)) for a, b in retained),
                    changed_vs_frozen=len(diffs["frozen"]), changed_vs_first=len(diffs["first"]),
                    changed_vs_issue=len(issue), first_difference=contrast,
                    prior_updates=self.before.curve.count, next_updates=self.after.curve.count,
                    observed_offset=self.observed, posture_before=self.before.proposals(model),
                    posture_next=self.after.proposals(model),
                    prior_posture_updates=self.before.stage.count, next_posture_updates=self.after.stage.count,
                    turn=bool(self.arcs), response_available=self.lag is not None,
                    apparent_lateral_mm_s=[round(v*1000, 3) for v in self.velocity] if self.velocity else None,
                    prior_bias_error_mm_s=errors, reasons=self.reasons)


def replay(record, model, memory, *, reference=None):
    """Stage both learners locally. Only a complete audit can return a new memory.

    reference is an earlier public held target. With none supplied, take the
    current held reference as zero. All live-shaped local copies use zero.
    """
    players = None
    trace, marks = Trace(), []
    curves = dict(carry=memory.curve, first=memory.first_curve, frozen=Curve())
    predictions = {k: [] for k in curves}
    for event in reader.iter_events(record):
        if isinstance(event, reader.Observation):
            if event.start is None:
                continue  # final encoder reading only
            obs = replace(event, home=None, limits=None, since_activation=None, start=None,
                          frames=tuple(replace(f, point=None) for f in event.frames))
            if players is None:
                offset = observed_offset(obs.ref, obs.ref if reference is None else reference)
                players = {k: Player(model, curve, offset) for k, curve in curves.items()}
            for k, player in players.items():
                predictions[k].append(player.predict(obs))
            if not predictions["carry"][-1].ended:
                for f in obs.frames:
                    if f.face is not None and f.ball is not None:
                        marks.append((f.stamp, (f.ball[0]-obs.blade[0])*.076/obs.blade[2]))
        elif isinstance(event, reader.Receipt):
            for player in players.values():
                player.accept(event)
            trace.observe(obs, predictions["carry"][-1], event)
    attempt = reader.parse(record)
    reasons = audit._audit(attempt, players["carry"].stop)
    arcs = guarded(trace.points[:28]) if trace.enabled else ()
    lag = response(trace.ref, trace.q) if arcs and len(trace.q) >= 9 else None
    if not trace.enabled:
        reasons.append("no paired engagement")
    elif not trace.ref:
        reasons.append("no overlapping active receipt")
    elif not arcs:
        reasons.append("no supported turn")
    velocity = deflection(marks, arcs[0][3]) if arcs else None
    after = memory
    residual = None
    if not reasons:
        curve = memory.curve.update(arcs, lag)
        stage = memory.stage
        if velocity is not None:
            residual = velocity[1]-dot(model["response"], (velocity[0], offset))
            stage = stage.update(velocity[0], residual)
        after = Memory(curve, stage, memory.first_curve if memory.first_curve.count else curve,
                       memory.first_stage if memory.first_stage.count else stage)
    return Review(attempt, predictions, reasons, memory, after, offset, velocity, residual, arcs, lag, players["carry"])


def verify_simulation(row, *, posture, model):
    """Match only a strict 60-read simulation. Never call this on user copies."""
    audit.verify_match(row)
    expected = row.before.stage.propose(model) if posture else 0
    if row.observed != expected:
        raise ValueError("Unexpected starting posture")


class Session:
    """Local reviews have one held reference and no record of a preparation move."""
    def __init__(self, model):
        self.model = model
        self.memory = Memory()
        self.reference = self.last = self.synthetic = None

    def consume(self, record):
        flag = record.get("synthetic", False)
        if type(flag) is not bool or self.synthetic is not None and flag != self.synthetic:
            raise ValueError("Inconsistent recording type")
        first = record["exchanges"][0]["start"]
        start = record.get("start")
        if start is None and flag:
            start = first
        if (type(start) not in (int, float) or not isfinite(start) or start > first
                or self.last is not None and start <= self.last
                or record.get("start") is not None and any(f["stamp"] <= start for f in record["samples"])):
            raise ValueError("Invalid attempt start")
        row = replay(record, self.model, self.memory, reference=self.reference)
        if row.observed != 0:
            raise ValueError("Changed held target")
        self.last = max(record["exchanges"][-1]["ack"],
                        (record.get("terminal_feedback") or {}).get("sampled", -float("inf")),
                        record["samples"][-1]["sampled"] if record["samples"] else -float("inf"))
        if self.reference is None:
            self.reference = row.attempt.steps[0].observation.ref
        self.synthetic, self.memory = flag, row.after
        return row
