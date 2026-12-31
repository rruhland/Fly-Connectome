"""Offline paired-camera study. Only the evaluator knows the presentation."""
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time, perf_counter_ns, thread_time_ns

import numpy as np

from . import field_proof129 as sensor, ready_clock92_panel as base
from .ready_clock92_panel import active, physics, sim, source

ROOT = Path("artifacts/cl2129_field_proof")
STOCK = ("drop", "carry", "copy", "shelf", "rear", "still")


def pins(*extra):
    items = [ROOT/"PROTOCOL.md", Path(__file__), Path(sensor.__file__), *extra]
    return dict(files={str(p): sha256(p.read_bytes()).hexdigest() for p in items},
                upstream=base.pins())


def image_pair(view, frames, shift):
    """Only the delivered, once-rotated, paired images. Match relative times."""
    a, b = view.side.full.recent, view.arm.full.recent
    def aligned(im):
        return replace(im, stamp=im.stamp-shift, processed=im.processed-shift)
    return (tuple(aligned(a[f.stamp]) for f in frames),
            tuple(aligned(b[f.wrist_stamp]) for f in frames
                  if f.wrist is not None and not f.wrist_repeated))


def render(i, j, scene):
    p, camera, _ = source.play.practice.prepare("mjpg-same", i)
    world = physics.Field(p[j])
    view = sim.Rolling(camera(j), world.start, batch=False, scene=scene)
    return p[j], world, view


def observe(actor, obs, view, frames, cadence, timings):
    tracker = actor.tracker
    count = len(tracker.checks)
    tracker.started = actor.active
    begin, cpu = perf_counter_ns(), thread_time_ns()
    if not actor.active:
        tracker.images = image_pair(view, frames, cadence.first)
    p = actor.predict(obs)
    cost, elapsed = thread_time_ns()-cpu, perf_counter_ns()-begin
    timings.append(["check" if count != len(tracker.checks) else
                    "active" if actor.active else "wait", cost, elapsed])
    return p


def wait(i, j, scene, model, *, setup=render):
    p, world, view = setup(i, j, scene)
    if view.blade is None:
        return dict(registered=False, checks=[], timings=[])
    cad = sim.Cadence("ready", j)
    actor = active.Actor(model, active.Curve())
    track = actor.tracker = sensor.Tracker()
    home = tuple(p[:5].tolist())
    timings, cue, reads = [], None, []
    while cad.now <= .45:
        now = cad.now
        enc, history = world.read(max(0., now))
        frames = view.take(now, history)
        q = tuple((p[:5]+np.r_[0., np.rint(enc), 0.]*sim.TICK).tolist())
        obs = active.reader.Observation(now-cad.first, None, q, home, None, None,
            view.blade, sim.shift(frames, cad.first), False, False, True)
        req = observe(actor, obs, view, frames, cad, timings)
        reads.append([now, len(frames), actor.gate, req.enabled])
        if req.enabled:
            cue = now
            break  # No active receipt on any waiting example.
        assert not req.ended and not any(req.change)
        actor.accept(active.reader.Receipt(home, now+.00064-cad.first, False, False,
                                           False, False, True))
        assert cad.next(frames, False)
    _, history = world.read(.5)
    t = history[history[:, physics.rig.c.CLOSING] > 0, 0]
    return dict(registered=True, cue=cue, paired=track.checks[0]["time"]+cad.first if track.checks else None,
                first=float(t[0]) if scene in ("drop","open","follow") and len(t) else None,
                checks=track.checks, timings=timings, reads=reads)


def store(name, obj):
    dst = ROOT/(name+".json.gz")
    with dst.open("xb") as f:
        f.write(gzip.compress(json.dumps(obj, sort_keys=True, allow_nan=False,
                                        separators=(",", ":")).encode(), mtime=0))


def load(name):
    with gzip.open(ROOT/(name+".json.gz")) as f:
        return json.load(f)


def study(name, scenes, *, setup=render, extra=()):
    import cv2
    cv2.setNumThreads(1)
    if (ROOT/(name+".json.gz")).exists():
        raise FileExistsError(name)
    start = process_time()
    inputs = pins(*extra)
    rows = []
    model = base.settings()
    original = json.load(gzip.open(base.ROOT/"mjpg-0.json.gz"))
    for scene in scenes:
        for j in range(8):
            row = wait(0, j, scene, model, setup=setup)
            if scene == "drop":
                old = original["groups"]["ready"][j]["record"]["active"]
                assert old==row["paired"] or abs(old-row["paired"]) < 1e-10
            if scene == "carry":
                assert original["scenes"]["carry"][j]["blocked"]==bool(row["paired"])
            print(scene, j, [t and round(t*1000) for t in map(row.get, ("paired","cue","first"))],
                  [[round(v["outside"], 3) if (v:=c[k]) else None for k in ("side","wrist")]
                   for c in row["checks"]], round(process_time()-start, 2), flush=True)
            rows.append(dict(j=j, scene=scene, **row))
    store(name, dict(pins=inputs, rows=rows, cpu=process_time()-start))


if __name__ == "__main__":
    if len(sys.argv)!=1 or not __debug__:
        raise ValueError("Run with assertions")
    study("pilot", STOCK)
