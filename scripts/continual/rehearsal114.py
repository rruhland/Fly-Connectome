"""CL2111 online learner for *offline* numeric replay. No device, files or clock."""

from dataclasses import dataclass
from math import isfinite, hypot, tanh

from . import face_lesson96, reversal111
from .face_lesson96 import clip, avg
from .ready_edge_memory import dot, _subtract_product
from .ready_clock92 import public, policy, Curve, Trace, reader, base, TICK

counts = base.counts
ROLES = ("carry", "fixed", "reset", "face_only", "curve_only")


@dataclass(frozen=True)
class Memory:
    curve: Curve = Curve()
    face: tuple = (0.,)*9 + (0,)


class Drive(face_lesson96.Drive):
    """CL2096 readout using the same ordered sum on Python 3.10 through 3.12+.

    The native drive sums NumPy scalar products in order. From Python 3.12,
    built-in sum of Python floats applies compensation and changes later updates.
    Use the explicit ordered dot from ready_edge_memory throughout this method.
    """
    def read(self,h,v,y,t,fresh,ref,u,q,dq):
        if (any(len(row)!=3 for row in (ref,u,q,dq)) or
                not all(map(isfinite,(h,v,y,t,*ref,*u,*q,*dq)))):
            raise ValueError("expected finite optical and public pitch measurements")
        self.past=[(.50*u[0]+.32*u[1]+.18*u[2])/6.,*self.past[:8]]
        past=self.past
        m=self.memory
        if fresh:
            self.speed=0.
            if self.reading is not None:
                last,then=self.reading
                dt=t-then
                if .010<=dt<=.100:
                    self.speed=clip((y-last)/(.20*dt))
                    norm=dot(past,past)
                    if norm>=.04:
                        error=self.speed-dot(m.weights,past)
                        self.errors.append(error)
                        if m.mode!="frozen":
                            change=.39*clip(error,1.6)/(.8+norm)
                            m.weights=[w+change*u0 for w,u0 in zip(m.weights,past,strict=True)]
                            m.n+=1
            self.reading=(y,t)
        sign=-1. if m.mode=="reverse" else 1.
        a=clip(sign*dot(m.weights[2:],past[:-2]))
        b=clip(sign*dot(m.weights[4:],past[:-4]))
        z,v0=clip((h-.065)/.10),clip(v/1.4)
        x=[1.,z,v0,abs(v0),z*v0,avg(ref)/20.,avg(u)/6.,
           clip((avg(ref)-avg(q))/14.),clip(avg(dq)/5.),clip(y/.014),
           self.speed,a,b,z*b,v0*a,(u[0]-u[2])/10.]
        return [18.*tanh(dot(x,m.w[k:k+16])/6.) for k in (0,16,32)]


def ridge(columns, target):
    """Four-bin response with the reference LAPACK column order, scalar only.

    Subtract one fused dot per entry before the column pivot. Forward and
    backward substitution use fused differences in the original update order.
    """
    a = [[dot(u, v)+(12. if i == j else 0.) for j, v in enumerate(columns)]
         for i, u in enumerate(columns)]
    b = [dot(u, target) for u in columns]
    n = len(a)
    for j in range(n):
        for i in range(n):
            d = 0.
            for k in range(min(i, j)):
                d = _subtract_product(d, a[i][k], a[k][j])
            a[i][j] += d
        pivot = max(range(j, n), key=lambda k: abs(a[k][j]))
        a[j], a[pivot] = a[pivot], a[j]
        b[j], b[pivot] = b[pivot], b[j]
        for i in range(j+1, n):
            a[i][j] *= 1./a[j][j]
    for i in range(n):
        for j in range(i):
            b[i] = _subtract_product(b[i], a[i][j], b[j])
    for i in reversed(range(n)):
        for j in reversed(range(i+1, n)):
            b[i] = _subtract_product(b[i], a[i][j], b[j])
        b[i] /= a[i][i]
    return b


def response(ref, q):
    estimates = []
    for j in range(3):
        du = [b[j]-a[j] for a, b in zip(ref, ref[1:])]
        dq = [b[j]-a[j] for a, b in zip(q, q[1:])]
        cols = [[sum(du[max(0, t-hi+1):max(0, t-lo+1)]) for t in range(len(du))]
                for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 9))]
        a, b, c, d = ridge(cols, dq)
        estimates.append((2*a-c)+(b-.5*d))
    return tuple(estimates)


def update(curve, arcs, lag):
    # Exact two-component timing contrast of the acquired player.
    result = curve.update(arcs, None)
    if not arcs or lag is None or hypot(*lag) <= 1.e-6:
        return result
    arm, tip = clip((lag[0]-.22)/.40, 1.6), clip((lag[2]-.42)/.27, 1.6)
    timing = _subtract_product(.7*arm, -.3, tip)
    body = .74*curve.body[0]+timing, .74*curve.body[1]+1.
    return Curve(result.matrix, result.rhs, body, result.count)


class Actor(policy.Player):
    """One read at a time. A proposal cannot change the observed held target."""

    def __init__(self, model, memory, role="carry"):
        if role not in ROLES:
            raise ValueError("Unknown replay control")
        super().__init__(model, memory.curve, 0)
        mode = "frozen" if role in ("fixed", "curve_only") else "carry"
        motor = face_lesson96.Skill(model["face"], mode)
        motor.restore(memory.face)
        self.drive = Drive(motor)
        self.detector = reversal111.Detector()
        self.stamp = self.trigger = None
        self.y = 0.
        self.idle = False

    def _command(self, obs, ref, q, dq, cue):
        fresh = False
        if cue.stamp != self.stamp:
            mark = next((f for f in reversed(obs.frames) if f.stamp == cue.stamp
                         and f.face is not None and f.processed <= obs.time), None)
            if mark is not None:
                self.y = (obs.blade[1]-mark.face[1])*.076/obs.blade[2]
                self.stamp = cue.stamp
                fresh = True
        delta = self.drive.read(cue.height, cue.speed, self.y, cue.stamp, fresh,
                                ref, self.rate, q, dq)
        original = self.weights
        self.weights = list(original)
        for j, bias in enumerate(delta):
            self.weights[12*j] += bias
        try:
            return super()._infer(ref, q, dq, cue)
        finally:
            self.weights = original

    def predict(self, obs, *, idle_gap=False):
        if self.pending is not None:
            raise ValueError("Receipt due before the next observation")
        if (len(obs.ref) != 5 or len(obs.q) != 5 or obs.blade is None or
                not all(map(isfinite, (*obs.q, *obs.ref, obs.time)))):
            raise ValueError("Invalid measurements")
        if self.when is None:
            self.zero, self.home = obs.q, obs.ref
            if idle_gap:
                raise ValueError("Gap on initial observation")
        else:
            dt = obs.time-self.when
            continuous = (.008-1e-8 <= dt <= .085+1e-8 and self.idle and not self.active
                          and obs.ref == self.expected == self.home) if idle_gap else (
                              .016-1e-8 <= dt <= .055+1e-8)
            if not continuous:
                self.stop = self.stop or "feedback interrupted"
        if (not obs.valid or obs.hold or obs.resumed or self.expected is not None and
                any(abs(a-b) > .51*TICK for a, b in zip(self.expected, obs.ref, strict=True))):
            self.stop = self.stop or "feedback interrupted"

        self.when, self.pending = obs.time, obs.ref
        # CL2111 replaces the paired engage bit. The underlying strict tracker
        # supplies only its chosen stamp. The two height screens see this same
        # stamp so a single screen suffices for both the gate and movement.
        vision = self.tracker.observe_frames(obs.time, obs.blade, obs.frames)
        cue, fresh = self.screen.read(obs.frames, obs.blade, vision.stamp, obs.time)
        trigger = False
        if not self.active and not self.stop:
            self.detector.push(obs.frames, obs.blade, obs.time)
            check = self.detector.read(cue) if fresh else None
            if check:
                self.trigger = [obs.time, cue.stamp, cue.height, cue.speed, cue.dt, *check]
                self.active = trigger = True
        elif self.active and cue is None:
            self.stop = self.stop or "expired"
        ref = counts(obs.ref, self.home)[1:4]
        q = counts(obs.q, self.zero)[1:4]
        if self.active and (max(map(abs, ref)) > 34 or max(map(abs, self.rate)) > 8):
            self.stop = self.stop or "outside simulated practice"
        enabled = self.active and not self.stop
        change = (0.,)*5
        reason = self.stop or "waiting"
        if enabled:
            change = self._command(obs, ref, q, base._subtract(q, self.last_q), cue)
            reason = "new exposure" if fresh else "recent exposure"
        self.last_q = q
        return base.Proposal(change, enabled, bool(self.stop), reason, cue, trigger, vision.rebound)

    def accept(self, receipt):
        ref = self.pending
        super().accept(receipt)
        self.idle = (not self.stop and not self.active and receipt.valid and receipt.wrote is False
                     and receipt.retained is False and receipt.issued == ref)


@dataclass
class Review:
    before: Memory
    after: Memory
    proposals: list
    attempt: reader.Attempt
    actor: Actor
    reasons: list
    arcs: tuple
    lag: tuple | None


def replay(record, model, memory=Memory(), role="carry"):
    """Commit only on successful completion. Never consume an unissued proposal as feedback."""
    if role == "reset":
        memory = Memory()
    actor, trace = Actor(model, memory, role), Trace()
    proposals, reasons = [], []
    for event in reader.iter_events(record):
        if isinstance(event, reader.Observation):
            if event.start is None:
                continue  # terminal feedback is an endpoint only
            gap = record["exchanges"][len(proposals)].get("idle_gap", False)
            obs = public(event)
            proposal = actor.predict(obs, idle_gap=gap)
            proposals.append(proposal)
            start = event.start
        elif isinstance(event, reader.Receipt):
            actor.accept(event)
            trace.observe(obs, proposal, event)
            if event.hold or event.resumed or not event.valid or event.ack-start > .050+1e-8:
                reasons.append("interrupted exchange")
    attempt = reader.parse(record)
    reasons.extend(attempt.reasons)
    if actor.stop not in (None, "expired"):
        reasons.append(actor.stop)
    if not trace.ref:
        reasons.append("no overlapping active receipt")
    arcs = policy.guarded(trace.points[:28]) if trace.enabled else ()
    lag = response(trace.ref, trace.q) if arcs and len(trace.q) >= 9 else None
    after = memory
    if not reasons:
        # CL2111 may retain a face correction without an admitted turn.
        curve = (memory.curve if role in ("fixed", "face_only")
                 else update(memory.curve, arcs, lag))
        after = Memory(curve, tuple(actor.drive.memory.save()))
    return Review(memory, after, proposals, attempt, actor, list(dict.fromkeys(reasons)), arcs, lag)
