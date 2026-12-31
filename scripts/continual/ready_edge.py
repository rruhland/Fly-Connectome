"""CL2018. Scalar CL1992 follow law for strict, saved Ready observations only."""
from math import exp, floor, isfinite

from . import field_vision
from .field_session import Proposal
from .edge_return_session import Screen
from .release_optics import _paired
from .ready_kit_motor import TICK, counts
from .ready_edge_memory import ZERO, clip, dot, total


def _bound(want, ref, rate):
    def room(left):
        return min(left, floor((left+4)/2))
    lo = max(-8., rate-4., -room(34.+ref))
    hi = min(8., rate+4., room(34.-ref))
    # Match NumPy's clipping order even in displaced coordinates.
    return min(hi, max(lo, round(want)))


def _rates(weights, ref, rate, q, dq, cue):
    """CL1956 in shifted coordinates, preserving fractional braking limits."""
    z = clip((cue.height-.065)/.10, -1., 1.5)
    v = clip(cue.speed/1.4, -1.5, 1.5)
    fields = ref, rate, tuple(x-y for x, y in zip(ref, q)), dq
    means = [total(x)/3. for x in fields]
    scales = 18., 5., 10., 5.
    common = [1., z, v, abs(v), max(z, 0.)*v]
    common.extend(m/s for m, s in zip(means, scales))
    result = []
    for j in range(3):
        own = [(fields[i][j]-means[i])/scales[i] for i in range(3)]
        raw = dot(common+own, weights[12*j:12*j+12])
        result.append(_bound(raw, ref[j], rate[j]))
    return result


def _target(parameters, state, tilt, offset, drift):
    level, slope, timing, trust = state
    context = [1., trust*(level-.65)/.05, trust*slope/.04, trust*timing]
    context = [clip(x, -2.5, 2.5) for x in context]
    logit = total(x*w*.6 for x, w in zip(context, parameters[-4:]))
    strength = 1./(1.+exp(-clip(logit, -9., 9.)))
    a, b, c = clip(tilt/.04, -2., 2.), clip(offset/.05, -2., 2.), clip(drift/.13, -2., 2.)
    x = a, abs(a), c, b, a*context[3], abs(b)
    scales = 2.1, 1.3, 1.2, 1.4, 1.1, 1.1
    return [strength*dot(x, [v*s for v, s in zip(parameters[j:j+6], scales)])
            for j in (0, 6, 12)]


def _subtract(x, y):
    return tuple(a-b for a, b in zip(x, y, strict=True))


class Player:
    """One shadow. Accept observed targets before any subsequent prediction."""

    def __init__(self, model, memory, *, idle_tilt=None):
        self.prior_updates = memory.count
        self.weights = memory.weights(model)
        self.state = memory.estimate()
        self.parameters = model["steer"]
        self.tilt = 0. if idle_tilt is None else idle_tilt
        if (len(self.weights) != 36 or len(self.parameters) != 22
                or not all(map(isfinite, (*self.weights, *self.parameters, self.tilt)))):
            raise ValueError("Incompatible demonstration")
        self.screen = Screen()
        self.tracker = field_vision.Observer()
        self.when = self.pending = self.stop = None
        self.expected = self.shift = None
        self.active = False
        self.center = self.last = self.rate = self.last_q = ZERO
        self.drift = self.max_shift = 0.

    def _infer(self, ref, q, dq, cue):
        if self.screen.fresh:
            self.drift += .45*(clip(self.screen.speed, -.38, .38)-self.drift)
        goal = _target(self.parameters, self.state, self.tilt, cue.lateral, self.drift)
        delta = [clip(.4*(clip(x, -29., 29.)-p), -4., 4.) for x, p in zip(goal, self.center)]
        base = _rates(self.weights, _subtract(ref, self.center), _subtract(self.rate, self.last),
                      _subtract(q, self.center), _subtract(dq, self.last), cue)
        step = tuple(_bound(b+d, r, u) for b, d, r, u in zip(base, delta, ref, self.rate))
        # Only the part that survives both braking and the actual exchange
        # can shift a coordinate. Do not advance the proposal in lieu of issue.
        # Keep the original operation order. Removing the addition and
        # subtraction can perturb floor-based braking on subsequent reads.
        offset = tuple(clip(s-((b+d)-d), min(0., d), max(0., d)) for s, b, d in zip(step, base, delta))
        self.shift = step, offset
        return tuple(x*TICK for x in (0., *step, 0.))

    def predict(self, obs):
        if self.pending is not None:
            raise ValueError("Missing receipt")
        if len(obs.ref) != 5 or len(obs.q) != 5 or not all(map(isfinite, (*obs.q, *obs.ref, obs.time))):
            raise ValueError("Invalid feedback")
        if self.when is None:
            self.zero, self.home = obs.q, obs.ref
        elif not .016-1.e-8 <= obs.time-self.when <= .055+1.e-8:
            self.stop = self.stop or "feedback interrupted"
        if not obs.valid or obs.hold or obs.resumed or (self.expected is not None and
                any(abs(a-b) > .51*TICK for a, b in zip(self.expected, obs.ref, strict=True))):
            self.stop = self.stop or "feedback interrupted"
        self.when, self.pending = obs.time, obs.ref
        frames, tracker = obs.frames, self.tracker
        prior = max([tracker._wrist, *(f.wrist_stamp for f in frames[:-1] if f.wrist is not None)])
        vision = tracker.observe_frames(obs.time, obs.blade, frames)
        last = frames[-1] if frames else None
        gate = _paired(vision, tracker._rest, list(tracker._track.points)[-3:], last, prior)
        paired = gate == "paired"
        cue, fresh = self.screen.read(frames, obs.blade, vision.stamp, obs.time)
        if self.active and cue is None:
            self.stop = self.stop or "expired"
        if fresh and paired and not self.stop:
            self.active = True
        ref = counts(obs.ref, self.home)[1:4]
        q = counts(obs.q, self.zero)[1:4]
        if self.active and (max(map(abs, ref)) > 34 or max(map(abs, self.rate)) > 8):
            self.stop = self.stop or "outside simulated practice"
        enabled = self.active and not self.stop
        change = (0.,)*5
        # CL1958 reports a fresh cue after expiry as waiting. The episode
        # stays ended and never re-engages, even if the ball reappears.
        reason = "waiting" if self.stop == "expired" and cue is not None else self.stop or "waiting"
        if enabled:
            change = self._infer(ref, q, _subtract(q, self.last_q), cue)
            reason = "new exposure" if fresh else "recent exposure"
        self.last_q = q
        self.gate, self.visibility, self.strict = gate, vision.reason, vision.engage
        return Proposal(change, enabled, bool(self.stop), reason, cue, paired, vision.rebound)

    def accept(self, receipt):
        if self.pending is None:
            raise ValueError("Unexpected receipt")
        if (not receipt.valid or receipt.hold or receipt.resumed or receipt.ack is None
                or len(receipt.issued) != 5 or not all(map(isfinite, receipt.issued))
                or not self.when <= receipt.ack <= self.when+.050):
            self.stop = self.stop or "invalid or interrupted receipt"
        else:
            self.rate = counts(receipt.issued, self.pending)[1:4]
            self.expected = receipt.issued
        if self.shift is not None:
            step, offset = self.shift
            self.last = tuple(d if not self.stop and s == u else 0.
                              for d, s, u in zip(offset, step, self.rate))
            self.center = tuple(p+d for p, d in zip(self.center, self.last))
            self.max_shift = max(self.max_shift, *map(abs, self.center))
            self.shift = None
        self.pending = None
