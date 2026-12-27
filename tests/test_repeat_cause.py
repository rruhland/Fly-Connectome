import json
from pathlib import Path

import numpy as np

from scripts.continual.repeat_cause import ROOT, counts, first_failure, pins, read, summarize
from scripts.continual.repeat_cause_cue import cues


def test_strict_speed_and_stop_with_consecutive_lifts():
    h = np.array([[0, 0, 0, .1, 0], [.051, .045, .070, .2, 0],
                  [.05, .065, .020, .3, 0], [.21, .08, .070, .4, 0]])
    assert counts(h, .2) == 0
    assert counts(h, .5) == 1
    assert counts(h, .5, 50) == 0
    assert first_failure([.05, .044, .077, .3, 0], .3) == ["outside", "late", "slow", "low"]
    assert first_failure([0] * 5, 1.) == ["absent"]


def test_cue_uses_two_distinct_stamps_available_during_control():
    def frame(i, vz, t, y):
        return {"choice": i != 1, "i": i, "obs": {"samples": [None, dict(vz=vz, y=y, t=t)]}}
    trace = [frame(1, 1, 0., 1.), frame(2, -1, .25, 4.),
             frame(3, 1, .5, 2.), frame(4, 1, .5, 4.)]
    assert cues(trace) is None
    assert cues(trace + [frame(5, 1, .75, 1.)]) == (5, 2., -4.)


def test_verified_development_comparison():
    data = read(ROOT / "results.json.gz")
    cue = json.loads((ROOT / "cue.json").read_bytes())
    for d in (data, cue):
        assert pins(map(Path, d["pins"])) == d["pins"]
    lively = [r for r in data["rows"]["switch"] if r["actor"] == "prior" and r["level"] > .7]
    stats = summarize(lively)
    assert stats == data["stats"]["switch"]["prior"]["lively"]
    assert stats["branches"]["original"]["reached"] == [44, 22, 1, 0, 0]
    assert stats["branches"]["y"]["reached"] == [44, 41, 5, 0, 0]
    assert stats["branches"]["x"]["total"] == 67
    assert stats["branches"]["y"]["lost"] == 0
    gained = [r for r in cue["rows"] if r["actor"] == "prior" and r["pair_gain"]]
    assert len(gained) == 19 and len({r["seed"] for r in gained}) == 8
    assert all(r["cue"][2] * r["vy"] > 0 and r["lead_ms"] > 0 for r in gained)
