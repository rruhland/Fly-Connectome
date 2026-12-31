"""CL2070 offline causality, counterexamples, mechanics and denominator checks."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import passive_turn70 as eye, passive_turn70_wait as review
from scripts.continual import passive_turn70_live as live, passive_turn70_score as score
from scripts.continual import passive_turn70_scene as stress

EXAMPLE = Path("artifacts/cl2029_rebound_pair/simulated-wait1.json")


def example():
    return json.loads(EXAMPLE.read_bytes())


def test_gravity_crossing_and_second_mark_are_exact_on_ideal_arc():
    def point(t):
        return t, .026 + (1.1 if t>=0 else -2.)*t - 4.905*t*t, 0.
    t, velocity = eye._fit(*(point(s) for s in (-.11, -.07, -.03)))
    event = eye.Turn(t, velocity, .55, True)
    assert t == pytest.approx(0.) and velocity == pytest.approx(2.)
    assert review.intersection(event, point(.031), point(.061)) == pytest.approx(0.)
    assert review.intersection(event, point(.031), point(.18)) is None


def test_one_offline_numeric_copy_and_no_lookahead():
    record = example()
    data = review.read(EXAMPLE)
    assert data["status"] == "apparent turn" and data["wrist_rose"]
    assert data["checked_ms"] > data["sampled_ms"] > data["side_stamp_ms"] > data["predicted_stamp_ms"]
    origin = record["rows"][0]["stamp"]
    record["rows"] = [r for r in record["rows"] if round((r["sampled"]-origin)*1e3,2)<=data["sampled_ms"]]
    small = review.assess(record)
    assert small["sampled_ms"] == data["sampled_ms"] and "checked_ms" not in small
    record["rows"].pop()
    assert review.assess(record)["status"] == "no measured turn"


def test_clock_fault_profile_and_undated_wrist():
    record = example()
    for row in record["rows"]:
        row["wrist"] = None
    assert review.assess(record)["status"] == "no measured turn"
    record["interval_fault"] = True
    assert review.assess(record)["status"] == "timing interruption"
    for key,value in (("profile","v3"),("active",0)):
        with pytest.raises(ValueError):
            review.assess(dict(example(), **{key:value}))
    record = example()
    record["rows"][0]["wrist"][1] = 1.
    with pytest.raises(ValueError):
        review.assess(record)


def test_duplicate_key_refused(tmp_path):
    path = tmp_path/"copy.json"
    path.write_text(EXAMPLE.read_text().replace('{"blade"', '{"blade":[],"blade"'))
    with pytest.raises(ValueError):
        review.read(path)


def test_repeated_wrist_stale_frames_and_moving_blade_do_not_trigger():
    packets = list(review.batches(example()))
    for mode in ("repeat", "stale", "blade"):
        observer = eye.Observer()
        for now,blade,frames in packets:
            if mode == "repeat":
                frames = [replace(f, wrist_repeated=True) for f in frames]
            if mode == "blade":
                frames = [replace(f, face=(blade[0]+8.,blade[1])) for f in frames]
            _, cue = observer.read(now+(.1 if mode=="stale" else 0.), blade, frames)
            assert cue is None
    t,b,f = packets[0]
    with pytest.raises(ValueError):
        eye.Observer().read(t, b, (replace(f[0],processed=t+.001),))


def test_delay_requires_new_observation():
    delay = eye.Delay()
    t,b,f = next(review.batches(example()))
    est = eye.Observer().read(t,b,f)[0]
    assert not delay.read(est, True)
    assert not delay.read(replace(est,time=t+3/30), False)
    assert not delay.read(replace(est,time=t+4/30,reason="no new frame"), False)
    assert delay.read(replace(est,time=t+4/30), False)


def test_suspended_arc_never_contacts_the_blade():
    for brake in stress.BRAKING.values():
        points = np.array([stress.descent(t, .18, brake) for t in np.arange(-.1, .5, .0001)])
        assert abs(points.max()-.18)<1.e-6 and points.max()<=.18
        assert np.max(np.abs(np.diff(points, 2)))/1.e-8 <= brake+1.e-5


def test_occluded_turn_is_a_counterexample():
    cases = live.archive.load(stress.PATH)
    assert cases["source"] == stress.source()
    e = score.evaluate(cases["rows"][0]["pinch"])
    assert e["first"]["turn"] is not None and e["first"]["learned"] is None
    line = live.archive.load(live.old.optics.ROOT/"original-0.json.gz")["trials"]["line"]
    e = score.evaluate(line)
    assert e["first"]["turn"] is None and e["first"]["paired"] is not None


def test_active_reissue_branch_and_tampering():
    assert live.inputs() == live.LOCK.read_text()
    group = live.archive.load(live.ROOT/"room-0.json.gz")
    first = group["rows"][group["histories"]["turn"][0]["row"]]
    assert group["histories"]["turn"][0]["row"] == group["histories"]["frozen"][0]["row"]
    assert first["start"]/30. > first["hits"][0][3] and first["hits"][0][0] == 0.
    assert not np.any(first["command"][:first["start"]])
    make = lambda:live.live.prior.player("curve")
    score.reissue(first, make(), "turn")
    for field in ("future","old_time","command"):
        changed = deepcopy(first)
        if field == "future":
            changed["log"][0][3][0]["processed"] = 1.
        elif field == "old_time":
            changed["confirm"] = [1]
        else:
            changed["command"][first["start"]][1] += 1.
        with pytest.raises(AssertionError):
            score.reissue(changed, make(), "turn")
    delay = group["rows"][group["histories"]["delay"][0]["row"]]
    d = score.report.branch(first, delay)
    assert d["rounded"] > d["at"] and d["image"] > d["at"]
    changed = deepcopy(first)
    changed["vision"][d["at"]]["hashes"] = "not the same image"
    with pytest.raises(AssertionError):
        score.report.branch(changed, delay)


def test_complete_denominators_and_nonpromotion():
    result = json.loads((live.ROOT/"summary.json").read_text())
    stationary = result["stationary"]
    assert sum(stationary[n]["negative"]["n"] for n in ("original","shift","reversal")) == 180
    assert stationary["indistinguishable"]["n"] == 60
    assert stationary["reversal"]["negative"]["turn"] == 24
    active = result["active"]
    assert active["reissued"] == 60*60*6
    for k in score.ROLES:
        d = active["phases"]["all"][k]
        assert d["n"] == sum(d["failures"].values()) == 60
        assert d["failures"].get("pair",0) == d["combined"][2]
        assert d["active"] >= d["moved"]
    if "teacher" in result:
        from scripts.continual import passive_turn70_opportunity as mechanical
        assert mechanical.verify() == result["teacher"]


def test_latest_completed_wrist_can_disagree_with_nearest():
    from scripts.continual.passive_turn70_pair import assign
    side = [(t, t+.0045, [336., 310., 80.], [336., 216., 21.]) for t in (-.35, -.32, -.29, .001)]
    wrist = [(.0,.001,None,[240.,250.,21.]), (.020,.021,None,[240.,275.,22.]),
             (.028,.039,None,[240.,287.,22.])]
    a,b = (assign(side,wrist,.00481,x)["rows"][-1] for x in (False,True))
    assert a["wrist"][0] == 0. and b["wrist"][0] == .020
    assert a["sampled"] == b["sampled"] and b["sampled"] < .039
