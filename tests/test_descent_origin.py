"""Tests for CL1943. Scorer checks use the archived numeric films only."""
from dataclasses import replace
import gzip
import json
import math
from pathlib import Path

import pytest

from scripts.continual import descent_origin as eye, descent_origin_score as initial
from scripts.continual import descent_origin_lesson as lesson, descent_origin_audit as audit
from scripts.continual import descent_origin_replay as replay


def synthetic():
    """Noiseless fall from a 200 mm gap at two distinct image scales."""
    frames = []
    for j in range(-5,3):
        at = j*.03
        d = .5*10*max(0.,at)**2/.02
        frames.append(eye.Pair(at+.05,at+.04,(0.,20*d,20.),(0.,220.,75.),
                               at+.04,(0.,25*d,25.)))
    return frames


def test_camera_clocks_and_single_missing_mark():
    frames = synthetic()
    t = frames[-1].read
    clock = eye.observe(frames,t,10.)
    assert clock.side_n == clock.wrist_n == 2
    assert clock.duration == pytest.approx(.2)
    assert eye.arrival(clock,t,.14)["both"] == pytest.approx(.2)
    assert eye.arrival(clock,t,.14,.016)["both"] == pytest.approx(.208)
    assert eye.observe(frames,t,10.,drop_side=True).side_n == 1
    frames[-1] = replace(frames[-1],wrist_at=frames[-2].wrist_at,wrist=frames[-2].wrist)
    assert eye.observe(frames,t,10.).wrist_n == 1
    none = eye.observe([],0,10.)
    assert eye.arrival(none,.2,.25)["both"] == .25


def test_no_future_images_or_nonfinite_clocks():
    frames = synthetic()
    with pytest.raises(ValueError):
        eye.observe(frames,frames[-2].read,10.)
    with pytest.raises(ValueError):
        eye.observe(frames,1.,math.nan)
    with pytest.raises(ValueError):
        eye.observe([*frames[:-1],replace(frames[-1],wrist_at=.5)],1.,10.)
    with pytest.raises(ValueError):
        eye.observe(frames[::-1],1.,10.)


def test_future_and_scene_fields_do_not_enter_initial_forecast():
    path = Path("artifacts/cl1909_motion_return/rehearsal/active-0.json.gz")
    film, = json.loads(gzip.decompress(path.read_bytes()))
    g = -json.loads(initial.GRAVITY.read_text())["symmetric"][0][3]
    target = initial.estimate(film,g)
    first = next(t for t in film["trace"] if t["choice"])
    visible = [d for d in film["detections"] if d["gate"]["read"]<=target["now"]]
    for d in visible:
        d["gate"] = {k:d["gate"][k] for k in ("stamp","read")}
    exposed = dict(trace=[first],detections=visible)
    assert initial.estimate(exposed,g) == target


def test_phase_cap_and_carry():
    p = eye.arrival(eye.Origin(0.,0.,.25,2,2),.1,.15)
    h = eye.phases(6.,p)
    assert h["both"]==6.5 and h["reverse"]==5.5
    prior = dict.fromkeys(lesson.CUES,-.03)
    old = dict.fromkeys(lesson.CUES,-.01)
    estimate = lesson.forecast(p,prior,[old])
    assert estimate["prior"]==pytest.approx(.22)
    assert estimate["updated"]==pytest.approx(.23)
    assert estimate["latest"]==pytest.approx(.24)


@pytest.mark.parametrize("module,path",[(initial,initial.TIMING),(lesson,lesson.RESULT),(audit,audit.RESULT)])
def test_numeric_reports(module,path):
    saved = json.loads(path.read_text())
    assert module.run() == saved
    assert all(initial.digest(Path(k))==v for k,v in saved["pins"].items())


def test_action_ledger():
    data = json.loads(gzip.decompress(replay.RESULT.read_bytes()))
    assert all(initial.digest(Path(k))==v for k,v in data["pins"].items())
    records = data["rows"]
    assert len(records)==120 and len({r["seed"] for r in records})==72
    assert sum(r["start"] is None for r in records)==3
    for k in replay.KEYS:
        report = data["report"]["all"][k]
        assert report["n"] == sum(r[k]["n"] for r in records)
        assert report["floor"] == sum(min(r[k]["shifts"]) for r in records)
        assert report["strong"] == sum(min(r[k]["upper"]) for r in records)
        assert report["n"]-161 == report["gains"]-report["losses"]
        assert all(abs(r["phases"][k]-r["phases"]["base"])<=.50000001 for r in records)
        assert all(r[k]["first_write"]==(r[k]["first"]==r["start"]+1) for r in records if r["start"] is not None)
    assert not any(r["prior"]["before_first"] and r["prior"]["n"]>r["base"]["n"] for r in records)
