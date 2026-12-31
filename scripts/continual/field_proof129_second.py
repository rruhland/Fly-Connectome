"""Stationary two-camera tests of the two observation times. No motion."""
from pathlib import Path
import sys
from time import process_time, perf_counter_ns, thread_time_ns

from . import field_proof129_dual as sight, field_proof129_wait as pilot, field_proof129_shift as shift
from .field_proof129_wait import active, base, sim, ROOT

FAMILIES = ("pilot", "varied", "striped")


def setup(name, i, j, scene):
    if name == "pilot":
        return pilot.render(i, j, scene)
    return shift.setup(name, i, j, scene)


def dependencies():
    return (*shift.dependencies(), ROOT/"SECOND_LOOK.md", Path(__file__), Path(sight.__file__),
            Path(sight.contrast.__file__), Path(sight.reversal111.__file__))


def decision(actor, obs, view, frames, cadence, timings):
    begin, cpu = perf_counter_ns(), thread_time_ns()
    if not actor.active:
        actor.tracker.images = pilot.image_pair(view, frames, cadence.first)
    p = actor.predict(obs)
    cost, elapsed = thread_time_ns()-cpu, perf_counter_ns()-begin
    timings.append([actor.tracker.event, cost, elapsed])
    return p


def watch(name, j, scene, model, old):
    p, world, view = setup(name, 0, j, scene)
    assert old["registered"] == (view.blade is not None)
    if view.blade is None:
        return dict(checks=[], turn=None, timings=[])
    cad = sim.Cadence("ready", j)
    actor = sight.Actor(model, active.Curve(), "watch")
    home = tuple(p[:5].tolist())
    timings = []
    while cad.now <= .45:
        now = cad.now
        enc, history = world.read(max(0.,now))
        assert not any(enc)
        frames = view.take(now, history)
        obs = active.reader.Observation(now-cad.first, None, home, home, None, None, view.blade,
                                        sim.shift(frames,cad.first), False,False,True)
        req = decision(actor, obs, view, frames, cad, timings)
        assert not (req.enabled or req.ended or any(req.change))
        actor.accept(active.reader.Receipt(home, now+.00064-cad.first, False,False,False,False,True))
        assert cad.next(frames,False)
    checks, turn = actor.tracker.checks, actor.tracker.turn
    assert [{k:v for k,v in c.items() if k!="flanks"} for c in checks[:len(old["checks"])]] == old["checks"]
    _, hist = world.read(.75)
    hits = hist[hist[:,pilot.physics.rig.c.CLOSING]>0,0].tolist() if old["first"] else []
    assert not hits or hits[0]==old["first"]
    return dict(checks=checks, turn=turn, timings=timings, hits=hits)


def signal(r):
    early = next((c["time"]-7./30 for c in r["checks"] if sight.early(c)), None)
    late = r["turn"]["time"]-7./30 if r["turn"] and sight.late(r["turn"]) else None
    return early,late


def run(name):
    import cv2
    cv2.setNumThreads(1)
    if name not in FAMILIES or (ROOT/f"second-{name}.json.gz").exists():
        raise ValueError(name)
    start = process_time()
    inputs = pilot.pins(*dependencies(), ROOT/f"{name}.json.gz")
    model = base.settings()
    rows = []
    for old in pilot.load(name)["rows"]:
        scene, j = old["scene"], old["j"]
        row = watch(name, j, scene, model, old)
        rows.append(dict(scene=scene,j=j,**row))
        print(name, scene, j, [None if t is None else round(1000*t) for t in signal(row)],
              round(process_time()-start,1), flush=True)
    pilot.store("second-"+name, dict(rows=rows, pins=inputs, cpu=process_time()-start))


if __name__=="__main__":
    if not __debug__:
        raise ValueError("Run with assertions")
    for name in sys.argv[1:]:
        run(name)
