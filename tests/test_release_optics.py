import ast
from dataclasses import replace
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.continual import field_vision_score as old
from scripts.continual import release_optics as optics
from scripts.continual import release_optics_images as images
from scripts.continual import release_optics_score as score


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    count = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(count)


def test_observer_has_no_plant_or_command_dependencies():
    source = ast.parse(Path(optics.__file__).read_text())
    imports = set()
    for node in ast.walk(source):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.update([node.module] if getattr(node, "module", None)
                           else [x.name for x in node.names])
    assert imports == {"collections", "dataclasses", "math", "statistics",
                       "numpy", "cv2", "field_vision"}


@pytest.mark.parametrize("case", old.POSITIVE+old.NEGATIVE)
def test_bare_marks_never_supply_hand_evidence(case):
    observer = optics.Observer()
    reference = optics.fv.Observer()
    for row in old.challenge(case, .22, .032, .25):
        sample = observer.read(*row)
        assert sample.strict == reference.observe_frames(*row)
        assert sample.outward is None and sample.side_clear is None
        assert not sample.opening and not sample.cross


def scene(mode):
    side = np.full((480, 640, 3), 180, np.uint8)
    wrist = np.full((640, 480, 3), 180, np.uint8)
    for t, blade, frames in old.challenge("clear", .22, .032, .25):
        a, b = [], []
        for f in frames:
            image, other = side.copy(), wrist.copy()
            x, y, radius = map(round, f.ball)
            xf, yf, wr = map(round, f.wrist)
            moving = y > 140
            for sign in (-1, 1):
                center = 325+sign*(42 if moving and mode != "closed" else 29)
                h = y if mode == "closed" else 135
                cv2.rectangle(image, (center-9, 24), (center+9, h), (90, 108, 122), -1)
            if mode == "shelf":
                cv2.rectangle(image, (x-7, y), (x+7, y+46), (90, 108, 122), -1)
            if mode == "rear":
                cv2.rectangle(other, (xf-60, yf-7), (xf, yf+7), (90, 108, 122), -1)
            cv2.circle(image, (x, y), radius, (10, 145, 250), -1)
            cv2.circle(other, (xf, yf), wr, (10, 145, 250), -1)
            a.append(optics.Image(f.stamp, f.processed, image))
            b.append(optics.Image(f.wrist_stamp, f.wrist_processed, other))
        batch = optics.Images(optics.Image(-1., -.98, side), optics.Image(-1., -.98, wrist),
                              tuple(a), tuple(b) if mode != "missing" else ())
        yield t, blade, frames, batch


@pytest.mark.parametrize("mode,opening,cross", [
    ("visible", True, True), ("closed", False, False), ("shelf", False, False),
    ("rear", True, False), ("missing", True, False),
])
def test_identical_mark_trajectory_distinct_support(mode, opening, cross):
    obs = optics.Observer()
    values = [obs.read(*r) for r in scene(mode)]
    assert any(v.paired for v in values)
    assert any(v.opening for v in values) == opening
    assert any(v.cross for v in values) == cross


@pytest.mark.parametrize("bad", ("future", "wrong_frame", "repeated", "late_ready"))
def test_unavailable_image_cannot_create_evidence(bad):
    observer = optics.Observer()
    for t, blade, frames, batch in scene("visible"):
        if t < .10 or not frames:
            observer.read(t, blade, frames, batch)
            continue
        f = batch.side[-1]
        broken = {"future": replace(batch, side=(replace(f, processed=t+.01),)),
                  "wrong_frame": replace(batch, side=(replace(f, stamp=f.stamp-.001),)),
                  "repeated": replace(batch, side=(f, f)),
                  "late_ready": replace(batch, empty_side=replace(batch.empty_side, processed=t))}
        with pytest.raises(ValueError):
            observer.read(t, blade, frames, broken[bad])
        return
    pytest.fail("no delivered test frame")


def test_repeated_wrist_and_absent_blade():
    observer = optics.Observer()
    for t, blade, frames, batch in scene("visible"):
        if t > .08:
            frames = tuple(replace(f, wrist_repeated=True) for f in frames)
        result = observer.read(t, blade, frames, batch)
        assert not result.paired
    assert not observer.read(1., None, ()).opening
    assert not observer.fingers


def test_braking_limited_motion():
    t = np.arange(0., .40, .0005)
    y = np.array([images._travel(x, 9.5, 13., 1.12) for x in t])
    speed = np.diff(y)/.0005
    assert 0. < y[-1] < .12
    assert max(speed) <= 1.12+1e-10 and min(speed) >= -1e-10 and speed[-1] == 0.
    assert max(abs(np.diff(speed)))/.0005 <= 13.+1e-8


def test_suspension_and_drop_look_identical_until_braking():
    params = score.sim.d.draw(np.random.default_rng(196500), 8, 60, "quick").params[0]
    a, b = (score._passive(params, 19650000, False, name) for name in ("drop", "line"))
    first = next(k for k in range(score.READS) if a["hashes"][k] != b["hashes"][k])
    assert first > a["first"]["cross"]
    assert a["history"][:first] == b["history"][:first]


def test_fork_replay_matches_independent_actions():
    params = score.sim.d.draw(np.random.default_rng(196500), 8, 60, "quick").params[0]
    motor = np.load(score.sim.audit.MOTORS["quick"])["weights"]
    args = (params, motor, 19650000, False, "proxy")
    shared = dict(score._runs(*args, score.GATES))
    assert shared["paired"]["start"] < shared["strict"]["start"]
    assert not shared["opening"]["active"] and not shared["cross"]["active"]
    assert all(shared[k] == dict(score._runs(*args, [k]))[k] for k in score.GATES)
    strict = score.sim.run(params, score.sim.session.Session(motor),
                           score.sim.view(19650000, False, "proxy"))
    del strict["decision_ms"]
    assert strict == {k: v for k, v in shared["strict"].items() if k != "history"}


def test_archived_cues_and_missing_channels():
    results = json.loads(gzip.decompress((score.ROOT/"earlier.json.gz").read_bytes()))
    assert results["pins"] == score.pins()
    assert results["rows"] == score.earlier()
    holds = [r for r in results["rows"]["archived"] if r["offer"] == 8]
    assert len(holds) == 8
    assert sum(r["cues"]["paired"] is not None for r in holds) == 4
    assert all(r["cues"]["opening"] is None and r["cues"]["cross"] is None for r in holds)


def test_original_phase_and_earlier_pinch_archives():
    from scripts.continual import release_optics_archive as archive
    result = json.loads(gzip.decompress((score.ROOT/"archive.json.gz").read_bytes()))
    assert result["pins"] == archive.pins()
    assert result["phase"] == archive.phases()
    assert result["phase"]["B"]["mjpg"]["strict"]["engage"] == 0
    assert result["phase"]["B"]["mjpg"]["paired"]["engage"] == 12
    original = json.loads(gzip.decompress((archive.source.ROOT/"marks.json.gz").read_bytes()))
    for trial, expected in zip(result["support"]["rows"], original["fresh"], strict=True):
        assert (trial["seed"], trial["case"], trial["digests"]) == (
            expected["seed"], expected["kind"], expected["digests"])
    assert result["support"]["summary"]["genuine"]["cross"]["n"] == 0


def test_late_start_remains_in_powered_denominator():
    records = json.loads(gzip.decompress((score.ROOT/"hands.json.gz").read_bytes()))
    saved = records["rows"]["shift_quick"]["cross"][9]
    seed, params = score._draws("quick")
    motor = np.load(score.sim.audit.MOTORS["quick"])["weights"]
    fresh = dict(score._runs(params[9], motor, seed*100+9, True, "hands", ["cross"]))
    assert json.loads(json.dumps(fresh["cross"])) == saved
    assert saved["start"]/30 > saved["hits"][0][3]
    assert not saved["first"] and saved["power"] == 3


def test_obscured_support_failures_are_preserved():
    raw = json.loads(gzip.decompress((score.ROOT/"passive.json.gz").read_bytes()))
    rows = raw["rows"]
    assert raw["pins"] == score.pins()
    assert len(rows) == 24*(len(images.NEGATIVES)+2)
    shelf = [r for r in rows if r["case"] == "shelf" and r["first"]["cross"] is not None]
    assert len(shelf) == 1 and shelf[0]["seed"] == 19581003
    assert shelf[0]["history"][4]["side"] is False
    assert shelf[0]["history"][5]["cross"] and not shelf[0]["history"][5]["wrist"]
    lines = [r for r in rows if r["case"] == "line"]
    assert len(lines) == 24
    assert sum(r["first"]["cross"] < r["first_difference"] for r in lines) == 18
    for case in lines:
        clean = next(r for r in rows if r["case"] == "drop" and r["seed"] == case["seed"]
                     and r["shift"] == case["shift"])
        at = case["first_difference"]
        assert case["hashes"][:at] == clean["hashes"][:at]
        assert case["hashes"][at] != clean["hashes"][at]
        assert case["history"][:at] == clean["history"][:at]
