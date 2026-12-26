"""CL1489. Offline checks for sequential CL1442 drops under a new startup estimate.

The caller checks the provenance of the first scalar and the fixture assignment.
Here we condition on that scalar and on stored perception. We do not rerender
images, reconstruct the detector or independently solve contact physics.
"""
import json
import subprocess
from unittest.mock import patch

import numpy as np

from . import motion_quality as motion

MM = (35, 40, 45, 50, 55)
STEP = 360/4096


def powered(contacts, mm=45):
    n = 0
    for hit in contacts[1:]:
        assert np.isfinite([hit["speed"], hit["rise"]]).all()
        if hit["speed"] <= .05 or hit["rise"] < mm/1000:
            break
        n += 1
    return n


def interval(row):
    active = [i for i, t in enumerate(row["trace"]) if t["started"] and not t["stopped"]]
    if not active:
        return set()
    assert active[0] > 0 and active == list(range(active[0], active[-1]+1))
    return set(active)


def movement(row, active):
    """Five-axis motion starting at the read before common activation."""
    if not active:
        return None
    trace = row["trace"][min(active)-1:max(active)+1]
    assert len(trace) == len(active)+1
    values = {}
    for kind in ("issued", "measured"):
        x = np.array([v[kind] for v in trace])
        stats = motion.score(np.arange(len(x))/30, x, motion.AXES)
        rapid = 0
        for speed in (np.diff(x, axis=0)*30).T:
            i = np.flatnonzero(abs(speed) > motion.THRESHOLD)
            turns = i[1:][np.diff(np.sign(speed[i])) != 0]
            rapid += int((np.diff(turns) <= 3).sum())
        values[kind] = dict(stats["arm"], fast=rapid)
    return values


def matched(rows_by_mode):
    """Return two records with motion by mode on identical active timestamps."""
    assert rows_by_mode and all(len(v) == 2 for v in rows_by_mode.values())
    result = []
    for j in range(2):
        offer = {k: v[j] for k, v in rows_by_mode.items()}
        seed, = {r["seed"] for r in offer.values()}
        assert len({tuple(r[k] for k in ("angle", "level", "offer", "release_z", "sign"))
                    for r in offer.values()}) == 1
        active = set.intersection(*(interval(r) for r in offer.values()))
        result.append(dict(seed=seed, seconds=len(active)/30,
                           motion={k: movement(r, active) for k, r in offer.items()}))
    return result


# Grading only. Replay every reference in one uninterrupted actuator, including
# warm, idle, Ready and the moving tail after expiry. No fresh ball simulations.
REPLAY = """
require('./scripts/continual/elbow_actuator.cjs').install();
const {session} = require('./scripts/continual/session_play.cjs');
const config = JSON.parse(require('node:fs').readFileSync(0));
const tape = session(config)(config).warm;
console.log(JSON.stringify(tape.map(t=>[t.encoder, t.measured, t.events, t.onset])));
"""


def receipts(rows, mechanics):
    tape = [t for r in rows for seq in (r["warm"], r["idle"], r["prefix"]["prep"], r["trace"])
            for t in seq]
    packet = dict(pause=True, sign=rows[0]["sign"], mechanics=mechanics,
                  commands=[t["issued"] for t in tape])
    replay = json.loads(subprocess.check_output(["node", "-e", REPLAY],
                                               input=json.dumps(packet, allow_nan=False), text=True))
    for t, (encoder, measured, events, onset) in zip(tape, replay, strict=True):
        assert t["encoder"] == (encoder[1:4] if "obs" in t else encoder)
        assert t["measured"] == measured and t["events"] == events and t["onset"] == onset
    return len(tape)


def readiness(row, previous):
    from . import ready_span_score as span
    idle, prep, trace = row["idle"], row["prefix"]["prep"], row["trace"]
    assert len(idle) == 10 and len(prep) == 60 and len(trace) == 75
    assert all(v["issued"] == previous for v in row["warm"] + idle)
    assert row["estimate"] == row["cue"]["estimate"] and row["release_shift"] == 0.
    assert max(map(abs, row["prefix"]["origin"])) <= 18*STEP
    # Historical CL1181 accumulates increments in place. A fully zero JSON
    # reference can deserialize to integers, so provide a floating copy.
    prior = dict(trace=[dict(issued=list(map(float, previous)))])
    stats = span.check(row, prior)
    old = row["prefix"]["origin"]
    for tick, t in enumerate(trace, -15):
        assert t["i"] == tick and t["obs"]["now"] == tick/30
        if t["issued"] != old:
            assert t["started"] and not t["stopped"] and t["obs"]["allowed"]
        old = t["issued"]
    return dict(arrival=stats["arrival"], origin=row["prefix"]["origin"],
                estimate=row["estimate"], error=row["estimate"]-row["angle"])


def check(rows, g):
    """Validate a full pair in order. Expects ordinary CL1442 row dictionaries."""
    assert len(rows) == 2 and g in range(4)
    assert [r["offer"] for r in rows] == [0, 1]
    assert [r["seed"] for r in rows] == [142001+9*g, 142002+9*g]
    assert [len(r["warm"]) for r in rows] == [1, 0]
    assert rows[0]["angle"] == rows[1]["angle"]
    for row in rows:
        assert row["level"] == (.84 if g in (0, 3) else .76)
        assert row["sign"] == (1, -1, -1, 1)[g] and row["role"] == "online"
        assert row["mode"] == ("slow" if g < 2 else "roll") and row["flex"] and not row["swap"]
    from . import renew_motion as base, renew_motion_score as score, wrist_prior as wrist
    initial = rows[0]["estimate"]
    details = []
    material, previous = .62, [0.]*5
    with (patch.object(wrist, "estimate", lambda model, x: initial),
          base.condition("cl1434", "vision") as run, run.setup(g)):
        # CL1442 checks the carried body response, both readouts, their clocks,
        # quantization, relative and absolute clipping, and every pitch receipt.
        score.check(rows, g, None)
        mechanics = run.play.job.run.alternate(g)
        camera = run.play.Calibration("online")
        slope = json.loads(run.play.PRIOR.read_text())["slope"]
        for row in rows:
            cue = camera.read(row["x"])
            lesson = run.play.throw.learn(row["detections"], slope)
            assert cue == row["cue"] and lesson == row["lesson"]
            camera.update(row["x"], cue, lesson, row["prefix"]["origin"])
            optical = run.memory.observe(row["detections"],
                                         [(v["obs"]["now"], v["encoder"]) for v in row["trace"]])
            assert row["material_prior"] == material and row["material_lesson"] == optical
            material = run.memory.update(material, optical)
            ready = readiness(row, previous)
            previous = row["trace"][-1]["issued"]
            active = interval(row)
            thresholds = [powered(row["contacts"], m) for m in MM]
            details.append(dict(seed=row["seed"], run=thresholds[2], thresholds=thresholds,
                                end=row["end"], active=bool(active), ready=ready,
                                motion=movement(row, active), body=row["local_body"]))
    runs = [r["run"] for r in details]
    return dict(g=g, hits=sum(runs), runs=runs, reached=[sum(n >= k for n in runs) for k in (1, 2, 3, 4, 8)],
                mm=list(MM), thresholds=np.sum([r["thresholds"] for r in details], axis=0).tolist(),
                active=sum(r["active"] for r in details), rows=details, receipts=receipts(rows, mechanics))
