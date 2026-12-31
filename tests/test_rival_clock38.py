"""CL2038 causal deadlines, acquisition choices and recomputed reports."""
import json

import numpy as np
import pytest

from scripts.continual import rival_clock38 as arm, rival_clock38_history as history
from scripts.continual import rival_clock38_trial as trial, rival_clock38_score as score
from scripts.continual import rival_clock38_reissue as reissue
from scripts.continual import rival_clock38_pressure as audit

OUT = [.15, -.75, .9, .5, 3., .25]
IN = [-.13, .62, 1.1, .1, -3.2, .45]
HINT = [.15, .98, .4, .2, -3., .1]


def memory():
    return arm.Histories([arm.Clock(), arm.Clock(True)])


def test_causal_interval_and_reset():
    bank = memory()
    bank.begin(0)
    turn = arm.Interval(bank, HINT)
    turn.observe(-1, False, OUT)
    turn.observe(0, False, None)
    before = turn.schedules()["carry"][0]
    turn.observe(24, False, IN)
    turn.observe(25, True, OUT)
    assert bank.models["carry"][0].labels == []
    assert turn.schedules()["carry"][0] == before
    turn.observe(41, False, IN)
    turn.observe(42, False, IN)
    assert turn.first == 41
    assert [c.labels for c in bank.models["carry"]] == [[41], [16]]
    assert bank.models["reset"][1].labels == [16]
    assert bank.models["frozen"][0].labels == []
    bank.begin(1)
    assert bank.models["reset"][0].labels == []
    assert bank.models["carry"][1].labels == [16]


def test_missing_packets_censoring_and_simultaneous_receipt():
    reader = reissue.Receiver(memory().models["carry"])
    reader.read(7, False, None, {"guess": None})
    reader.read(23, True, None)
    reader.point()
    assert reader.memory.models["carry"][1].labels == []
    reader.read(29, False, None, {"guess": None})
    assert reader.clocks["carry"][0][1] == 46.
    reader.read(43, True, IN)
    assert reader.memory.models["carry"][1].labels == [0]
    with pytest.raises(ValueError):
        arm.features(IN, HINT, None)


def test_ridge_reads_only_closed_labels():
    bank = memory()
    for t in range(40):
        sample = arm.Interval(bank, HINT)
        sample.observe(0, False, OUT)
        sample.observe(20, True, OUT)
        backup = sample.schedules()
        sample.observe(35, False, IN)
        assert sample.schedules() == backup
    x, out = bank.estimate(OUT, HINT, None)
    assert x.shape == (13,)
    assert out["carry"][0] == pytest.approx(35., abs=.05)
    assert out["carry"][1] == 2.
    assert out["frozen"][0] == 46.
    assert arm.features(OUT, HINT, 23).shape == (14,)


def test_stamps_mask_the_future_and_delay_receipt_update():
    early = [(0, 35, 4)]
    late = [*early, (24, 2, 2)]
    assert arm.pulse(early, 23) == arm.pulse(late, 23)
    assert arm.pulse(late, 24) > arm.pulse(early, 24)
    assert arm.pulse(late, 29, 6) == arm.pulse(early, 29)
    assert arm.pulse(late, 30, 6) == arm.pulse(late, 30)
    assert arm.pulse(early, 34) == 1.
    assert arm.pulse(early, 45) == 0.
    for t in range(60):
        assert 0. <= arm.pulse(late, t) <= 1.
        assert arm.shift(late, t, "carry", arm.proposals()[1], np.ones(5))[2] <= 0.


def test_zero_preserves_the_prior_and_guard_stops_disqualify():
    outputs = {str(i): dict(grades=[False]*3, reason=None) for i in range(len(arm.proposals()))}
    rows = [dict(index=[4, 1, 2], results=outputs)]
    assert trial.select(rows) == 0
    outputs["3"]["grades"] = [True]*3
    assert trial.select(rows) == 3
    assert trial.select(rows, 4) == 0
    outputs["3"]["reason"] = "clearance"
    assert trial.select(rows) == 0


def test_proof_reconstruction():
    files = set()
    first = history.checked(history.ROOT/"history-earlier.json", files)
    expected, count = history.evaluate("earlier", files)
    assert json.loads(json.dumps(expected)) == first["rows"]
    assert first["n"] == count
    report = history.checked(score.REPORT, files)
    panel = "carry" if "carry" in report["timing"] else "next"
    proof = history.checked(history.ROOT/f"reissue-{panel}.json", files)
    assert proof["results"] == reissue.prove(panel)["results"]
    assert all(p["closed"]+p["censored"] == p["intervals"] for p in proof["results"].values())


def test_pressure_and_prior_timing():
    files = set()
    rows = [r for k in ("earlier", "next")
            for r in history.checked(history.ROOT/f"history-{k}.json", files)["rows"]]
    report = history.checked(history.ROOT/"pressure.json", files)
    assert audit.pressure(rows) == report["shots"]
    assert report["changes"] == audit.comparisons(set())
    assert report["shots"]["all"]["n"] == len(rows)


def test_recompute_all_gates():
    saved = history.checked(score.REPORT, set())
    check = score.summarize(True)
    for result in (saved, check):
        result.pop("cpu")
    assert saved == check
    if not saved["decision"]["transfer"]:
        assert not history.FINAL.exists()
        assert not any("cl2028_rival_fresh" in p for p in saved["pins"])
