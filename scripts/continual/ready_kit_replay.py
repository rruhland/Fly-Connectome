"""Ready v3 observer and receipt association. No score or device imports."""
from collections import Counter
from dataclasses import dataclass, replace
from math import ceil

from . import field_receipts as reader
from .ready_kit_motor import Playback, TICK, counts, encode


@dataclass
class Replay:
    attempt: reader.Attempt
    proposals: list
    visibility: Counter
    stop: str | None
    mismatch: list


def replay(record, weights):
    """Never predict from a request, receipt, ending, activation bit or summary."""
    session = Playback(weights)
    proposals, mismatch, visibility = [], [], Counter()
    for event in reader.iter_events(record):
        if isinstance(event, reader.Observation):
            if event.start is None:
                continue  # terminal read only closes the preceding measurement
            obs = replace(event, since_activation=None, home=None, limits=None,
                          frames=tuple(replace(f, point=None) for f in event.frames))
            proposal, status = session.predict(obs)
            proposals.append(proposal)
            visibility[status] += 1
        elif isinstance(event, reader.Request):
            continue  # validated by the reader, never fed into the policy
        else:
            actual = counts(event.issued, obs.ref)
            if actual != tuple(round(x/TICK) for x in proposal.change):
                mismatch.append(len(proposals)-1)
            session.accept(event)
    # Perform end-of-file eligibility and scoring checks only after prediction.
    return Replay(reader.parse(record), proposals, visibility, session.stop, mismatch)


def demonstration(trace):
    """Strict admission for the packaged simulated tapes only.

    PAN reviews never call this path. Check all receipts, even those after
    the feature window. Do not infer an executed change from a request alone.
    """
    a = trace.attempt
    if (len(trace.proposals) != 60 or len(a.steps) != 60 or trace.mismatch
            or not a.complete or trace.stop not in (None, "expired")):
        raise ValueError("Incomplete or mismatched simulated replay")
    samples = []
    for step, p in zip(a.steps, trace.proposals, strict=True):
        o, r = step.observation, step.receipt
        if (not o.valid or r is None or not r.valid or o.hold or o.resumed or r.hold
                or r.resumed or r.ack is None or not o.time <= r.ack <= o.time+.050
                or any(abs(u-x-y) > 1e-10 for u, x, y in zip(r.issued, o.ref, p.change))):
            raise ValueError("Unconfirmed simulated transition")
        if p.enabled:
            if not o.active or not (r.wrote or r.retained):
                raise ValueError("Missing simulated receipt")
            samples.append((o, p.cue))
    if samples and not a.eligible:
        raise ValueError("Ineligible simulated history")
    return encode(samples)


def delay(values):
    """Median, nearest-rank p95 and worst in milliseconds."""
    if not values:
        return None
    x = sorted(v*1000 for v in values)
    n = len(x)
    return [round(v, 2) for v in ((x[n//2]+x[(n-1)//2])/2, x[ceil(.95*n)-1], x[-1])]


def first_motion(attempt, axis):
    """Measured displacement from the read before the first changed target.

    A movement of either sign may already have been underway at that read.
    """
    first = None
    for o, r, after in attempt.transitions():
        if first is None:
            if abs(r.issued[axis]-o.ref[axis]) <= .5*TICK:
                continue
            first = o
        if abs(after.q[axis]-first.q[axis]) > .5*TICK:
            return round((after.time-first.time)*1000, 2)
    return None


def outside_bounds(steps, predictions, indices):
    outside = 0
    for i in indices:
        obs = steps[i].observation
        change = predictions[i].change
        outside += any(not lo <= x+dx <= hi for x, dx, (lo, hi) in
                       zip(obs.ref, change, obs.limits, strict=True))
    return outside


def review(record, weights, comparison=None):
    """Post hoc counts only. Do not return raw logs, positions or actions."""
    trace = replay(record, weights)
    a = trace.attempt
    steps = [s for s in a.steps if s.receipt is not None]
    frames = [f for s in steps for f in s.observation.frames]
    active = [s for s in steps if s.observation.active]
    origin = active[0].observation.time if active else None

    def relative(i):
        if i is not None and origin is not None:
            return round((steps[i].observation.time-origin)*1000, 2)

    def first(test):
        return next((i for i, p in enumerate(trace.proposals) if test(p)), None)

    retained = [any(abs(x-y) > .5*TICK for x, y in zip(o.q, after.q))
                for o, r, after in a.transitions() if r.retained]
    rates = [counts(s.receipt.issued, s.observation.ref)[1:4] for s in active]
    opening = max(map(abs, rates[0])) if rates else None
    # Measured pitch can move before a new request. Neither the direction
    # of the face nor an actual lift can be inferred from this timing alone.
    pitch_time = next((after.time for _, _, after in a.transitions()
                       if any(abs(after.q[j]-active[0].observation.q[j]) > .5*TICK
                              for j in range(1, 4))), None)
    changed = set(trace.mismatch)
    compared = [i for i, p in enumerate(trace.proposals) if p.enabled]
    contrast = None
    if comparison is not None:
        # Same logged references on both sides. Neither shadow issued a step.
        name, alternate = comparison
        saved = replay(record, alternate)
        shared = [i for i in compared if saved.proposals[i].enabled]
        diff = [i for i in shared if saved.proposals[i].change != trace.proposals[i].change]
        contrast = dict(motor=name, shared_reads=len(shared), changed_vs_broad=len(diff),
                        first_changed_ms=relative(min(diff, default=None)),
                        outside_local_bounds=outside_bounds(steps, saved.proposals, shared),
                        different_issued=len(set(shared).intersection(saved.mismatch)))
    return dict(
        exchanges=len(steps), active=len(active), terminal=len(steps) < len(a.steps),
        written=sum(s.receipt.wrote for s in steps), retained=sum(s.receipt.retained for s in steps),
        retained_endpoints=len(retained), moved_after_retained=sum(retained),
        decision_frames=len(frames), terminal_frames=sum(len(s.observation.frames)
                                                         for s in a.steps if s.receipt is None),
        missing_side=sum(f.ball is None or f.face is None for f in frames),
        missing_wrist=sum(f.wrist is None for f in frames),
        repeated_wrist=sum(f.wrist_repeated for f in frames),
        empty_reads=sum(not s.observation.frames for s in steps),
        host_to_read_ms=delay([s.observation.time-f.stamp for s in steps for f in s.observation.frames]),
        active_exchange_ms=delay([s.receipt.ack-s.observation.start for s in active]),
        active_ack_after_read_ms=delay([s.receipt.ack-s.observation.time for s in active]),
        first_motion_ms={joint:first_motion(a, j) for j, joint in enumerate(reader.JOINTS[:5])},
        opening_pitch_counts=opening,
        first_pitch_motion_ms=round(1000*(pitch_time-origin), 2) if pitch_time is not None else None,
        strict_cue_ms=relative(first(lambda p: p.confirm)),
        cue_seen=any(p.confirm for p in trace.proposals),
        visible_turns=sum(p.rebound for p in trace.proposals),
        stale_reads=trace.visibility["stale"], proposal_reads=len(compared),
        different_issued=sum(i in changed for i in compared),
        first_difference_ms=relative(min(changed, default=None)),
        proposals_outside_local_bounds=outside_bounds(steps, trace.proposals, compared),
        checkpoint_comparison=contrast,
        outside_practiced_step=sum(max(map(abs, v)) > 8 for v in rates),
        stop=trace.stop, stopped_ms=relative(first(lambda p: p.ended)),
        record_issues=list(a.reasons), unpaired=a.unpaired, motor_updates=0)
