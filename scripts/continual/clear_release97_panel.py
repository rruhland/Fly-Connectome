"""Offline CL2097 experiment. Simulated arm and public synthetic mark tapes only."""
import argparse
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import clear_release97 as experiment, ready_clock92_panel as base
from .ready_clock92_panel import sim, physics, active as clock

ROOT = Path("artifacts/cl2097_clear_release")
PIN = "287d04a6e2e6aa9fca8749bd38691d61ee06d17b469eb75492e29fbe03e173f5"
# time in evaluator seconds, independent departure cue, remove fingers
ROLES = {"ordinary": (0., False, False), "late": (.20, False, False),
         "remote": (.02, False, True), "departure": (.02, True, True),
         "frozen": (.02, True, True)}
FAULTS = {"missing": (None, False), "early": (.02, False), "departure": (.02, True),
          "late": (.20, False), "depart_missing": (None, True)}


class Remote(sim.images.Hand):
    """Optimistically assume no fixture, shadows or hands in either view."""
    def scene(self, t, frame):
        return super().scene(t, frame)[0], []


class View(sim.Rolling):
    def __init__(self, camera, initial, remove, scene):
        self.queue = sim.pairing.DeskQueue()
        self.side, self.arm = getattr(camera, "pair", camera)._streams
        self.start = sim.ORIGIN
        for sensor in (self.side, self.arm):
            sensor.next -= .4
            if sensor.full is not None:
                first = sim.images.cam.geometry(initial[0])
                hand = (Remote if remove else sim.images.Hand)(first.ball, camera.seed, scene)
                sensor.full = sim.images._Exposure(sensor.full, sensor.cfg, hand, first)
        self.blade = self.reference(list(self.side.read_until(self.start, initial, 0.))[-4:])


def observation(cadence, world, view, params, ref):
    now = cadence.now
    encoder, history = world.read(max(0., now))
    frames = view.take(now, history)
    q = (params[:5]+np.r_[0., np.rint(encoder), 0.]*sim.TICK).tolist()
    obs = clock.reader.Observation(now-cadence.first, None, tuple(q), tuple(ref), None,
                                   None, view.blade, sim.shift(frames, cadence.first), False, False, True)
    return frames, obs, q


def faults(params, camera, j, model, scene):
    """Hold through the whole wait. End each false positive before any active command."""
    actors = {k: experiment.Witness(model, clock.Curve(), departure=dep)
              for k, (_, dep) in FAULTS.items()}
    triggered = dict.fromkeys(actors)
    clocking = sim.Cadence("ready", j)
    world = physics.Field(params)
    view = View(camera, world.start, scene == "jam", "still" if scene == "jam" else scene)
    ref = params[:5].tolist()
    n = 0
    while clocking.now < 2.-1e-8:
        t = clocking.now
        frames, obs, _ = observation(clocking, world, view, params, ref)
        for k, a in actors.items():
            if triggered[k] is not None:
                continue
            mark = FAULTS[k][0]
            p = a.observe(obs, mark is not None and t >= mark and not a.received)
            if p.enabled:
                triggered[k] = t
                continue
            assert not any(p.change) and not p.ended
            ack = t+.0004+.0001+.00004+.0001
            a.accept(clock.reader.Receipt(obs.ref, ack-clocking.first, False, False, False, False, True))
        assert clocking.next(frames, False)
        n += 1
    assert triggered["missing"] is None and triggered["depart_missing"] is None
    return dict(triggered=triggered, registered=view.blade is not None, reads=n)


def test_offer(params, camera, j, model, curve, condition):
    marker, departure, remove = condition
    actor = experiment.Witness(model, curve, departure=departure)
    cadence = sim.Cadence("ready", j)
    world = physics.Field(params)
    view = View(camera, world.start, remove, "drop")
    if view.blade is None:
        return dict(record=None, end="missing registration", until=0.), curve
    ref = home = params[:5].tolist()
    record = sim.envelope(home, view.blade, view.start)
    stop, expiry = "Time limit", 2.
    received_read = None
    while cadence.now < 2.-1e-8:
        now = cadence.now
        frames, obs, q = observation(cadence, world, view, params, ref)
        if now >= marker and received_read is None:
            received_read = len(record["exchanges"])
        p = actor.observe(obs, received_read == len(record["exchanges"]))
        sim.capture(record, frames, now)
        if p.ended:
            assert p.reason == "expired" and record["active"] is not None
            record["terminal_feedback"] = dict(sampled=now, q=q, ref=ref)
            stop, expiry = "Optical stream expired", now
            break
        step = [round(x/sim.TICK) for x in p.change]
        issued = [v+n*sim.TICK for v, n in zip(ref, step, strict=True)]
        first = p.enabled and record["active"] is None
        if first:
            assert now >= marker and received_read is not None
            record["active"] = now
        wrote = bool(first or any(step))
        assert p.enabled or not wrote
        retained = p.enabled and not wrote
        delays = cadence.stages(wrote) if p.enabled else (.0004, .0001, .00004, .0001)
        sensed = now+delays[0]
        chosen = sensed+delays[1]
        before = chosen+delays[2]
        ack = before+delays[3]
        if p.enabled:
            world.receive(ack, clock.base.counts(issued, home)[1:4])
        actor.accept(clock.reader.Receipt(tuple(issued), ack-cadence.first, wrote, retained, False, False, True))
        line = dict(start=now-cadence.duration, sampled=now, sensed=sensed, chosen=chosen,
                    before_write=before, ack=ack, q=q+[0.], ref=ref+[0.], issued=issued+[0.],
                    late=False, wrote=wrote, request=[x/clock.reader.STRIDE for x in p.change])
        if p.enabled:
            line.update(output_caps_raw=[0]*6, retained=retained)
        record["exchanges"].append(line)
        ref = issued
        if not cadence.next(frames, p.enabled):
            stop, expiry = "Timing discontinuity", cadence.now
            break
    record["summary"] = dict(demo=False, role="pan", cycles=len(record["exchanges"]),
        captures=len(record["samples"]), detected_release=record["active"] is not None, end=stop)
    if stop == "Timing discontinuity":
        record["summary"]["interval_fault"] = {"interval_ms": cadence.gap*1000}
    replay = experiment.review(record, model, curve, departure, received_read)
    sim.verify(replay)
    result = sim.grade(world, record, expiry)
    result.update(record=record, end=stop, until=expiry, received_read=received_read, reasons=replay.reasons)
    return result, replay.memory


def study(mode, i, model):
    archive = json.load(gzip.open(base.ROOT/f"{mode}-{i}.json.gz"))
    params, camera, _ = base.source.play.practice.prepare(mode+"-same", i)
    groups = {k: [] for k in ROLES}
    memory = {k: clock.Curve() for k in groups}
    scenes = {k: [] for k in ("stay", "carry", "jam")} if mode == "mjpg" and i == 0 else {}
    start = process_time()
    for j, p in enumerate(params):
        cache = {}
        for role, condition in ROLES.items():
            curve = memory[role]
            key = (condition, curve)
            if mode == "proxy" and role == "remote":
                # Projection never draws hands. Confirm equality directly
                # between 0 and 20 ms pulses on the paired-only readout.
                assert not cache[(ROLES["ordinary"], curve)][0].get("active") or (
                    cache[(ROLES["ordinary"], curve)][0]["start"] >= .02)
            if key not in cache:
                cache[key] = test_offer(p, camera(j), j, model, curve, condition)
            row, learned = cache[key]
            memory[role] = curve if role == "frozen" else learned
            groups[role].append(dict(row, before=asdict(curve), after=asdict(memory[role])))
            if role == "ordinary":
                old = archive["groups"]["ready"][j]
                assert all(row[k] == old[k] for k in row if k != "received_read"), (mode, i, j)
        if mode == "proxy":
            assert groups["remote"][j]["record"] == groups["ordinary"][j]["record"]
        for scene in scenes:
            label = "still" if scene == "stay" else scene
            result = faults(p, camera(j), j, model, label)
            if scene != "jam":
                original = archive["scenes"][label][j]
                expected = original["until"] if original["blocked"] else None
                assert result["triggered"]["early"] == expected
            scenes[scene].append(result)
        if mode == "mjpg":
            print(mode, i, j, "CPU", round(process_time()-start, 3), flush=True)
    return dict(groups=groups, scenes=scenes, mode=mode, room=i)


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def main():
    import cv2
    cv2.setNumThreads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=base.ROOMS)
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Need assertions")
    assert sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest() == PIN
    model = base.settings()
    for i in range(base.ROOMS[args.mode]):
        start = process_time()
        path = ROOT/f"{args.mode}-{i}.json.gz"
        payload = encode(study(args.mode, i, model))
        if args.record and not path.exists():
            with path.open("xb") as out:
                out.write(gzip.compress(payload, mtime=0))
        assert gzip.decompress(path.read_bytes()) == payload
        print(args.mode, i, "CPU", round(process_time()-start, 3), flush=True)


if __name__ == "__main__":
    main()
