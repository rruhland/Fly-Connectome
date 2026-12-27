import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import blade_warning as warning

ROOT = Path("artifacts/cl1927_blade_warning")


def read(path):
    if path.suffix==".gz":
        with gzip.open(path) as f:
            return json.load(f)
    return json.loads(path.read_text())


def test_equal_progress_and_no_extrapolation():
    for motion in ([1.,4.,6.,8.],[2.,6.,16.],[3.,13.,9.,15.,19.]):
        assert warning.ratio(.63*np.asarray(motion),motion)==pytest.approx(.63)
    assert warning.ratio([0.,2.,3.],[0.,3.,2.]) is None


def test_nearby_and_opposite_evidence_are_disjoint():
    history = [({"gain":v},None) for v in (.2,.45,None,.55,.8)]
    assert warning.select({"gain":.5},history,"gain")==[1,3]
    assert warning.select({"gain":.5},history,"gain",True)==[0,4]
    assert warning.select({"gain":None},history,"gain")==list(range(5))


def test_diagnostic_ignores_current_write_and_unavailable_evidence():
    film, = read(ROOT/"rehearsal/constant/active-2.json.gz")
    a = warning.actor.observe(film["trace"],film["detections"])
    ix = next(i for i,t in enumerate(film["trace"]) if t["obs"]["now"]==a.req.at)
    trace = film["trace"][:ix+1]
    del trace[-1]["issued"]
    visible = [v for v in film["detections"] if v["gate"]["read"]<=a.req.at]
    b = warning.actor.observe(trace,visible)
    assert warning.signature(a)==warning.signature(b)
    assert all(v is None for v in warning.changes(warning.signature(a),[]).values())
    b.views.clear()
    assert warning.signature(b)["gain"] is None


@pytest.mark.parametrize("name",["stress.json.gz","results.json.gz","comparison.json"])
def test_hashes(name):
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in read(ROOT/name)["pins"].items())


def test_restored_observations_change_score_only_through_memory():
    data = read(ROOT/"results.json.gz")
    assert len(data["holds"])==2
    for key in ("constant","speed","constant_first","speed_first"):
        a,b = [data["rows"][k][key] for k in ("same","swap")]
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            if i%6 in (0,1):
                assert x==y
            if i%6 in (4,5) and x["forecast"]:
                assert x["forecast"]["gain"]==y["forecast"]["gain"]
                assert x["contact"]==y["contact"]
            if x["forecast"]:
                assert x["lead"]>0
        assert not a[10]["active"] and not b[10]["active"]


def test_no_credit_for_ball_only_changes():
    table = read(ROOT/"summary.json")
    for name in ("constant","speed","constant_first","speed_first"):
        assert table["same_"+name]["later"]["change"]["flags"]==2
        assert table["swap_"+name]["replacement"]["change"]["flags"]==4
        assert table["swap_"+name]["restore"]["change"]["flags"]==1
        assert table["swap_"+name]["change"]["low"]==0
    assert [s["wins"] for s in table["paired"]]==[8,6]
    assert all(min(s["omit"])>0 for s in table["paired"])


def test_mechanical_outcomes_and_match():
    report = read(ROOT/"comparison.json")
    assert len(report["pairs"])==16
    assert sum(r["pitch_match"] for r in report["pairs"])==14
    for r in report["pairs"]:
        assert r["same"]["n"]>0 and r["swap"]["n"]>0
    assert sum(r["same"]["n"] for r in report["pairs"])==24
    assert sum(r["swap"]["n"] for r in report["pairs"])==22
