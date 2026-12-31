"""CL2018. Offline chronological comparisons. No simulation, device or filesystem API."""
from collections import Counter
from dataclasses import dataclass, replace
from math import radians

from . import field_receipts as reader
from .ready_edge import Player, TICK, counts
from .ready_edge_memory import Curve, Trace


@dataclass
class Replay:
    attempt: reader.Attempt
    proposals: dict
    next_memory: Curve
    player: Player
    reasons: list
    trace: Trace
    gates: Counter


def _audit(attempt, stop):
    """Check the entire attempt, including any suffix after optical expiry."""
    reasons = list(attempt.reasons)
    if stop not in (None, "expired"):
        reasons.append(stop)
    last = None
    for step in attempt.steps:
        o, r = step.observation, step.receipt
        if last is not None and not .016-1.e-8 <= o.time-last <= .055+1.e-8:
            reasons.append("clock gap")
        last = o.time
        if r is None:
            continue
        if r.hold or r.resumed:
            reasons.append("optical hold")
        if (not o.valid or not r.valid or r.ack is None or not o.time <= r.ack <= o.time+.050
                or r.ack-o.start > .050+1.e-8):
            reasons.append("incomplete exchange")
    return list(dict.fromkeys(reasons))


def replay(record, model, memory, *, idle_tilt=None, controls=True):
    """Predict all alternatives before reading the request or actual receipt."""
    players = {"carry": Player(model, memory, idle_tilt=idle_tilt)}
    if controls:
        players["frozen"] = Player(model, Curve(), idle_tilt=idle_tilt)
        if idle_tilt is None:
            for direction, angle in (("minus", -1.5), ("plus", 1.5)):
                players[direction] = Player(model, memory, idle_tilt=radians(angle))
    main = players["carry"]
    predictions = {name: [] for name in players}
    trace, gates = Trace(), Counter()
    for event in reader.iter_events(record):
        if isinstance(event, reader.Observation):
            if event.start is None:
                continue  # terminal feedback only closes a measured interval
            obs = replace(event, since_activation=None, home=None, limits=None, start=None,
                          frames=tuple(replace(f, point=None) for f in event.frames))
            for name, player in players.items():
                predictions[name].append(player.predict(obs))
            gates[main.gate] += 1
        elif isinstance(event, reader.Receipt):
            for player in players.values():
                player.accept(event)
            # CL1992 uses pre-write readings. The strict reader checks the
            # reference on each next read against this actual acknowledgment.
            trace.observe(obs, predictions["carry"][-1], event)
    attempt = reader.parse(record)
    reasons = _audit(attempt, main.stop)
    arcs, lag = trace.evidence()
    if not trace.enabled:
        reasons.append("no paired engagement")
    elif not trace.ref:
        reasons.append("no overlapping active receipt")
    elif not arcs:
        reasons.append("no supported arc")
    updated = memory if reasons else memory.update(arcs, lag)
    return Replay(attempt, predictions, updated, main, reasons, trace, gates)


def _pitch(p):
    return tuple(round(x/TICK) for x in p.change[1:4])


def _diff(predictions, alternative):
    return [i for i, (p, q) in enumerate(zip(predictions, alternative, strict=True))
            if p.enabled and q.enabled and _pitch(p) != _pitch(q)]


def _contrast(row, predictions, frozen, i):
    step = row.attempt.steps[i]
    o, r = step.observation, step.receipt
    after = row.attempt.steps[i+1].observation if i+1 < len(row.attempt.steps) else None
    valid = o.valid and r.valid
    return dict(read=i+1, elapsed_ms=round(1000*o.time, 3),
                carry=_pitch(predictions[i]), frozen=_pitch(frozen[i]),
                logged_active=o.active, retained=r.retained,
                observed_issue=counts(r.issued, o.ref)[1:4] if valid and o.active else None,
                measured_next=counts(after.q, o.q)[1:4] if valid and after and after.valid else None)


def report(row):
    """Local differences only. Logged encoder motion is never scored as a shadow outcome."""
    a = row.attempt
    main, frozen = row.proposals["carry"], row.proposals["frozen"]
    # Engagement depends on common observations and receipts, never proposals.
    common = [p.enabled for p in main]
    if any([p.enabled for p in ps] != common for ps in row.proposals.values()):
        raise ValueError("Mismatched engagement")
    active = [i for i, enabled in enumerate(common) if enabled]
    diff = _diff(main, frozen)
    first = _contrast(row, main, frozen, diff[0]) if diff else None
    idle = sum(not a.steps[i].observation.active for i in active)
    compared = [i for i in active if a.steps[i].observation.active and a.steps[i].receipt.valid]
    mismatches = sum(_pitch(main[i]) != counts(a.steps[i].receipt.issued,
                                              a.steps[i].observation.ref)[1:4] for i in compared)
    arcs, lag = row.trace.evidence()
    retained = [(o, following) for o, r, following in a.transitions() if r.retained]
    frames = [f for step in a.steps if step.receipt for f in step.observation.frames]
    record = dict(exchanges=len(main), prior_updates=row.player.prior_updates,
                  learned=not row.reasons, reasons=row.reasons, status=row.player.stop or
                  ("horizon" if active else "waiting"), logged_intervals=sum(1 for _ in a.transitions()),
                  retained_intervals=len(retained), moved_after_retained=sum(
                      any(counts(b.q, o.q)) for o, b in retained),
                  repeated_wrist=sum(f.wrist_repeated for f in frames),
                  missing_pair=sum(f.ball is None or f.face is None or f.wrist is None for f in frames),
                  paired_cues=row.gates["paired"], shared_reads=len(active),
                  shared_idle_reads=idle, confirmed_reads=len(compared), changed_from_issue=mismatches,
                  changed_from_frozen=len(diff), first_difference=first,
                  supported_arcs=sum(x[2] > 0 for x in arcs), lag_available=lag is not None,
                  estimate_after=[round(x, 6) for x in row.next_memory.estimate()])
    if "minus" in row.proposals:
        record["tilt_sensitivity"] = {k: len(_diff(main, row.proposals[k])) for k in ("minus", "plus")}
    return record


def verify_match(row):
    """Only exact, complete simulations can be linked to the saved grades."""
    a = row.attempt
    main = row.proposals["carry"]
    if len(a.steps) != 60 or len(main) != 60 or not a.complete:
        raise ValueError("Incomplete demonstration")
    active = False
    for step, p in zip(a.steps, main, strict=True):
        o, r = step.observation, step.receipt
        active |= p.enabled
        if (r is None or o.active != active or not r.valid or
                any(abs(x+u-y) > 1.e-10 for x, u, y in zip(o.ref, p.change, r.issued, strict=True))):
            raise ValueError("Unmatched simulated action")
    if _audit(a, row.player.stop) != ([] if active else ["inactive"]):
        raise ValueError("Missing simulated interval")
