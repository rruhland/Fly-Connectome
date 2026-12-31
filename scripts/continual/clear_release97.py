"""CL2097. Offline simulated event intervention, no device or action interface.

The event is one extra bit, never an estimated fact from the optical stream.
The test harness alone sets it. One instance per offer. Do not deploy.
"""
from dataclasses import replace

from . import ready_clock92 as clock


class Witness(clock.Actor):
    """Keep sensing while waiting for independent evidence. Never queue motion."""

    def __init__(self, model, curve, *, departure=False):
        super().__init__(model, curve)
        self.departure = departure
        self.received = self.started = self.permit_prediction = False

    def _infer(self, ref, q, dq, cue):
        if not self.permit_prediction:
            return (0.,)*5
        return super()._infer(ref, q, dq, cue)

    def observe(self, obs, pulse, *, idle_gap=False):
        if type(pulse) is not bool or pulse and self.received:
            raise ValueError("Expected a single test event")
        self.received |= pulse
        old_q = self.last_q
        self.permit_prediction = self.started
        p = super().predict(obs, idle_gap=idle_gap)
        if self.started:
            return p
        # After a paired detection, the ordinary tracker can remain active
        # while the witness is missing. Do not use its stale fallback to start.
        frame = obs.frames[-1] if obs.frames else None
        cue = p.cue
        fresh = frame is not None and cue is not None and cue.stamp == frame.stamp
        held = self.tracker._rest
        substitute = (self.departure and fresh and held is not None and
                      frame.stamp-held.t <= .24 and frame.wrist is not None and
                      not frame.wrist_repeated)
        if self.received and not self.stop and fresh and (p.enabled or substitute):
            self.permit_prediction = self.active = self.started = True
            q = self.last_q
            dq = clock.base._subtract(q, old_q)
            change = self._infer((0, 0, 0), q, dq, cue)
            return replace(p, enabled=True, change=change, reason="new exposure")
        # An expiry before activation invalidates the entire remaining wait.
        # Continuing the idle clock adds no synthetic terminal feedback.
        return replace(p, enabled=False, ended=False, reason=self.stop or "waiting")


def review(record, model, curve, departure, received_read):
    """Consume the exact same independent pulse on a strict numeric replay."""
    actor = Witness(model, curve, departure=departure)
    trace = clock.Trace()
    reasons, proposals = [], []
    for event in clock.reader.iter_events(record):
        if isinstance(event, clock.reader.Observation):
            if event.start is None:
                continue
            obs = clock.public(event)
            start = event.start
            gap = record["exchanges"][len(proposals)].get("idle_gap", False)
            p = actor.observe(obs, len(proposals) == received_read, idle_gap=gap)
            proposals.append(p)
        elif isinstance(event, clock.reader.Receipt):
            actor.accept(event)
            trace.observe(obs, p, event)
            if event.hold or event.resumed or not event.valid or event.ack-start > .050+1e-8:
                reasons.append("interrupted exchange")
    attempt = clock.reader.parse(record)
    reasons.extend(attempt.reasons)
    if actor.stop not in (None, "expired"):
        reasons.append(actor.stop)
    if not trace.ref:
        reasons.append("no overlapping active receipts")
    arcs = clock.policy.guarded(trace.points[:28]) if trace.enabled else ()
    if not arcs:
        reasons.append("no supported turn")
    if not reasons:
        lag = clock.policy.response(trace.ref, trace.q) if len(trace.q) >= 9 else None
        curve = curve.update(arcs, lag)
    return clock.Review(proposals, attempt, curve, actor.idle_gaps, list(dict.fromkeys(reasons)))
