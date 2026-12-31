"""Offline rolling arrivals, stage timing and independent holds for a public actor.

Create a new camera and actor per trial. A player has predict(observation) and
accept(receipt). The observation carries no simulated state or release label.
Camera, force and receipt schedules belong to this evaluator only. No devices.
"""
from dataclasses import replace
from math import isfinite

import numpy as np

from . import ready_clock92_stream as stream
from .ready_clock92_stream import physics, reader, TICK, active

PROFILES = ((8, 4), (12, 6), (16, 8))
C = physics.rig.c


class Rolling(stream.Rolling):
    """Keep the common mounted lens consistent with CL2087 Attached."""
    def __init__(self, camera, first, tool):
        self.shared = tool not in ("legacy", "rigid")
        if self.shared and tool not in ("desk_pitch", "mild", "strong"):
            raise ValueError("unsupported attachment")
        if isinstance(camera, stream.pairing.Latest):
            camera = camera.camera
        super().__init__(camera, self.view(first), batch=False)

    def view(self, x):
        if not self.shared:
            return x
        a = x.copy()
        a[:, C.FLEX] = 0.
        return a

    def take(self, now, history):
        return super().take(now, self.view(history))


def request(actor, obs, gap, idle_gap, previous):
    """A long idle sample can only continue a verified unchanged home.

    For a field_session.Session the idle guard has already validated the interval.
    Suppress only its ordinary-interval test, keeping the original measurement
    and all existing camera and joint state. Strict actors accept idle_gap directly.
    """
    if gap:
        if not (previous is not None and previous["wrote"] is False and
                not previous.get("retained") and not any(previous["request"]) and
                previous["ref"] == previous["issued"] and tuple(previous["issued"][:5]) == obs.ref and
                not actor.active and obs.valid and not obs.hold and not obs.resumed):
            raise ValueError("unsafe continuation across a gap")
        if not idle_gap:
            if (actor.when is None or not .055 < obs.time-actor.when <= .085+1.e-8 or
                    tuple(actor.home) != obs.ref or actor.pre_write is not None):
                raise ValueError("unverified idle interval")
            actor.when = None
    return actor.predict(obs, idle_gap=gap) if idle_gap else actor.predict(obs)


def positions(full, times):
    return full[full[:, 0].searchsorted(times+1.e-10, side="right")-1]


def window(full, t):
    """30 Hz joint samples and densely resolved blade movement in mm."""
    q = positions(full, t+np.arange(16)/30.)[:, C.Q]
    dense = full[(full[:, 0] > t+1.e-10) & (full[:, 0] <= t+.5+1.e-10)]
    a = np.vstack((positions(full, np.array([t])), dense))
    face = a[:, C.FACE]*1000.
    direct = np.diff(q, axis=0)
    angle = a[:, C.NORMAL]
    slip = np.linalg.norm(angle[1:]-angle[:-1], axis=1)
    return dict(axes=abs(direct).sum(0).tolist(), counts=float(np.linalg.norm(direct, axis=1).sum()),
                face_mm=float(np.linalg.norm(np.diff(face, axis=0), axis=1).sum()),
                rise_mm=float(np.ptp(face[:, 2])), end_mm=float(np.linalg.norm(face[-1]-face[0])),
                turn_deg=float(np.rad2deg(2.*np.arcsin(np.minimum(1., .5*slip))).sum()))


def grade(world, record, expiry):
    """Same two-second grade as CL2092, with a separate 1 s witness."""
    row = stream.grade(world, record, expiry)
    end = expiry if row["active"] else 0.
    _, full = world.read(max(world.when, end+1.))
    dense = full[1:1+row["markers"]]
    hits = C.contacts(dense)
    lift = physics.rig.play.lift
    heights = lift.common_heights(dense, C)
    scores = [lift.streak(hits, heights, h) for h in (.025, .045, .050)]
    assert scores[1] == row["power"]
    cut = row["power"]
    if record["summary"]["end"] == "Timing discontinuity":
        clip = dense[dense[:, 0] <= record["exchanges"][-1]["ack"]]
        cut = lift.streak(C.contacts(clip), lift.common_heights(clip, C), .045)
    ref, q = np.zeros((61, 5)), np.zeros((61, 5))
    t = np.arange(1, 61)/30.
    q[1:] = positions(full, t)[:, C.Q]
    issues = [r for r in record["exchanges"] if r["wrote"] or r.get("retained")]
    if issues:
        commands = [active.base.counts(r["issued"][:5], record["home"]) for r in issues]
        ref[1:] = np.vstack((np.zeros(5), commands))[np.searchsorted([r["ack"] for r in issues], t, side="right")]
    histories = np.stack((ref, q))
    axes = np.stack([physics.rig.play.s.audit.motion(histories[:, :, [j]]) for j in (1, 2, 3)], axis=1)
    hold = window(full, end)
    assert hold["counts"] == row["held"]
    row.update(scores=scores, cut=cut, axes=axes.tolist(), hold=hold, later=window(full, end+.5),
               impacts=[[float(v[3]), float(v[0]), float(h[1])] for v, h in zip(hits, heights, strict=True)])
    return row


def play(p, camera, j, actor, *, profile=(16, 8), law=None, tool="desk_pitch",
         extra_write=0., schedule="ready", idle_gap=False):
    """Judge one simulated attempt, mutating only the supplied camera and actor.

    Use schedule='ready' for public 51+j stage times or 'paced' for nominal active
    spacing after the same reactive idle. extra_write is seconds added on writes.
    The caller owns the actor's state and should persist updates only if eligible.
    A supplied profile validates the actor's actions. It does not choose a rate.
    """
    if (profile not in PROFILES or j not in range(8) or schedule not in ("ready", "paced", "receipt")
            or not isfinite(extra_write) or not 0. <= extra_write <= .009):
        raise ValueError("unknown simulated condition")
    clock = stream.Cadence(schedule, j)
    world = physics.Field(p, law=law, tool=tool)
    view = Rolling(camera, world.start, tool)
    ref = home = p[:5].tolist()
    record = None
    last = None
    speed = (0.,)*5
    stop, expiry = "Time limit", 2.
    while clock.now < 2.-1.e-8:
        now = clock.now
        encoder, history = world.read(max(0., now))
        frames = view.take(now, history)
        if view.blade is None:
            return dict(record=None, active=False, start=None, end="missing registration",
                        until=0., scores=[0]*3, power=0, cut=0, eligible=False)
        if record is None:
            record = stream.envelope(home, view.blade, view.start)
        gap = last is not None and now-last["sampled"] > .055
        q = (p[:5]+np.r_[0., np.rint(encoder), 0.]*TICK).tolist()
        obs = reader.Observation(now-clock.first, None, tuple(q), tuple(ref), None, None,
                                 view.blade, stream.shift(frames, clock.first), False, False, True)
        proposal = request(actor, obs, gap, idle_gap, last)
        stream.capture(record, frames, now)
        if proposal.ended:
            if proposal.reason != "expired" or record["active"] is None or any(proposal.change):
                raise ValueError("unexpected termination in simulated learning")
            record["terminal_feedback"] = dict(sampled=now, q=q, ref=ref)
            stop, expiry = "Optical stream expired", now
            break
        step = tuple(round(x/TICK) for x in proposal.change)
        if (len(step) != 5 or step[0] or step[-1] or (not proposal.enabled and any(step)) or
                any(a*TICK != b for a, b in zip(step, proposal.change)) or max(map(abs, step)) > profile[0] or
                max(abs(a-b) for a, b in zip(step, speed)) > profile[1]):
            raise ValueError("outside the simulated action envelope")
        speed = step
        issued = [a+b*TICK for a, b in zip(ref, step)]
        new = proposal.enabled and record["active"] is None
        if new:
            if now < 0.:
                raise ValueError("activation during static registration")
            record["active"] = now
        if bool(proposal.enabled) != (record["active"] is not None):
            raise ValueError("noncontiguous activation")
        wrote = bool(new or any(step))
        retained = bool(proposal.enabled and not wrote)
        stages = clock.stages(wrote) if proposal.enabled else (.0004, .0001, .00004, .0001)
        sensed = now+stages[0]
        chosen = sensed+stages[1]
        before = chosen+stages[2]
        ack = before+stages[3]+(extra_write if wrote else 0.)
        if proposal.enabled:
            if ack > now-clock.duration+.050000001:
                raise ValueError("simulated receipt late")
            world.receive(ack, active.base.counts(issued, home)[1:4])
        actor.accept(reader.Receipt(tuple(issued), ack-clock.first, wrote, retained, False, False, True))
        last = dict(start=now-clock.duration, sampled=now, sensed=sensed, chosen=chosen,
                    before_write=before, ack=ack, q=q+[0.], ref=ref+[0.], issued=issued+[0.],
                    late=False, wrote=wrote, request=[x/reader.STRIDE for x in proposal.change])
        if proposal.enabled:
            last.update(output_caps_raw=[0]*6, retained=retained)
        if gap:
            last["idle_gap"] = True
        record["exchanges"].append(last)
        ref = issued
        if not clock.next(frames, proposal.enabled):
            stop, expiry = "Timing discontinuity", clock.now
            break
    record["summary"] = dict(demo=False, role="pan", cycles=len(record["exchanges"]),
        captures=len(record["samples"]), detected_release=record["active"] is not None, end=stop)
    if stop == "Timing discontinuity":
        record["summary"]["interval_fault"] = {"interval_ms": clock.gap*1000}
    row = grade(world, record, expiry)
    row.update(record=record, end=stop, until=expiry, extended=clock.extended,
               substituted_timing=clock.replaced, eligible=reader.parse(record).eligible)
    return row
