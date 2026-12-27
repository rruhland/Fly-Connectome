import numpy as np
import pytest
from pathlib import Path
import json
import gzip

from scripts.continual import aim_margin as cue, aim_margin_review as review

ROOT = Path("artifacts/cl1898_aim_margin")


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.mark.parametrize("face",[None,[310,149,0],[500,200,np.nan],[14,225,55]])
def test_no_unsupported_estimate(face):
    assert cue.estimate(face) is None


def test_room_depends_on_scale():
    assert cue.estimate([315,305,76])["warning"]
    assert not cue.estimate([315,305,60])["warning"]
    assert cue.estimate([320,370,76])["tilt"]==0
    assert cue.estimate([320,170,88])["tilt"]==10
    assert cue.estimate([320,300,76])["space_mm"]==300


def test_abstain_on_empty_or_wrong_size():
    assert review.inspect(np.zeros((480,640,3),np.uint8)) is None
    with pytest.raises(ValueError):
        review.inspect(np.zeros((640,480,3),np.uint8))
    assert "No clear" in review.explain(None)


def test_one_calibration_per_group():
    d = read(ROOT/"results.json.gz")
    a,b = d["rows"]["0"],d["rows"]["80"]
    assert len(a)==len(b)==28
    for i in range(28):
        assert a[i]["aimed"]==b[i]["aimed"]==a[4*(i//4)]["aimed"]
        assert bool(a[i]["proof"])==bool(a[i]["aimed"]["change"])
        for r in (a[i],b[i]):
            if i<24:
                assert r["aim"]["same_ready"] and r["aim"]["height"]==r["normal"]["height"]
                assert r["normal"]["n"]<=r["aim"]["n"]
            else:
                assert not r["proof"]["removed"]
    assert sum(r["aim"]["n"] for r in b[:24])==15
    assert sum(r["aim"]["onset"] is not None for r in b[:24])==22


def test_inactive_controls():
    for i in range(24,28):
        for h in (0,80):
            r, = read(next((ROOT/str(h)/"online").glob(f"*-{i}.json.gz")))
            assert not any(t["started"] for t in r["trace"])


def test_alternate_setups_have_no_cropped_control_wins():
    d = read(ROOT/"stationary.json.gz")
    assert len(d["rows"])==96
    assert all(not r["modes"]["original"]["complete"] or r["modes"]["margin"]["complete"]
               for r in d["rows"])
    assert sum(r["modes"]["margin"]["complete"] for r in d["rows"])==46
    assert sum(r["warning"] is None for r in d["rows"])==11
