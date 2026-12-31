"""CL2117 support, live handoff and paired score invariants."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts.continual import low_return117 as live
from scripts.continual import low_return117_score as score


class Reader:
    """Stand in for a delayed acquired command with a deterministic support decision."""
    def __init__(self, skill, limits, forecast, previous, last):
        self.support = skill
        self.forecast = forecast
        self.use = None
        self.stroke = SimpleNamespace(frames=[], reads=[])

    def step(self, x, q, ref, original):
        k = len(self.stroke.frames)
        self.stroke.frames.append(x)
        if k == live.K:
            self.use = self.support
            self.stroke.reads.append((k, self.forecast))
        return np.ones(5)


@pytest.mark.parametrize("supported,height,expected", [
    (True, .76, True), (True, .759999, False), (True, .98, True),
    (False, 1., False), (True, float("nan"), False)])
def test_delayed_support_and_horizon(supported, height, expected):
    with patch.object(live.wide, "Wide", Reader):
        drive = live.Low(supported, None, [0, height], None, None)
    for k in range(48):
        cmd = drive.step(None, None, None, np.zeros(5))
        np.testing.assert_array_equal(cmd, np.full(5, float(expected and live.K <= k < 46)))
        assert drive.use is (None if k < live.K else expected)
    assert len(drive.reader.stroke.reads) == 1


def test_only_low_cues_and_recovery_clear_the_window():
    class Prior:
        def point(self):
            self.ordinary = SimpleNamespace(recovering=False)
            self.wide_skill, self.limits = True, None
            self.previous = self.previous_q = np.zeros(5)

        def cue(self, t, ref, f):
            self.branch = t

        def step(self, *args):
            return np.zeros(5)

    actor = live.extend(Prior)()
    actor.point()
    args = (False, None, None, None, None)
    with patch.object(live.wide, "Wide", Reader):
        for branch in ("wide", "rejoin", "high_front", None):
            actor.cue(branch, None, [0, .9])
            assert actor.active_low is None
        actor.cue("low", None, [0, .9])
    for _ in range(live.K):
        np.testing.assert_array_equal(actor.step(*args), np.zeros(5))
    np.testing.assert_array_equal(actor.step(*args), np.ones(5))
    np.testing.assert_array_equal(actor.previous, np.ones(5))
    actor.ordinary.recovering = True
    np.testing.assert_array_equal(actor.step(*args), np.zeros(5))
    assert actor.active_low is None


def test_prefix_and_displacement_counts():
    def event(index, prefix, before, after):
        def outcomes(wins):
            return {"grades": [dict(win=bool(v)) for v in wins]}
        return dict(prefix=prefix, index=index,
                    results=dict(archive=outcomes(before), low=outcomes(after)))
    rows = [event(["carry", 3, 0, 2], "a", [0,1,0], [1,1,1]),
            event(["frozen", 3, 0, 2], "a", [0,1,0], [1,1,1]),
            event(["carry", 8, 0, 4], "b", [1,0,1], [0,0,0])]
    assert score.change(rows, "low")["net"] == 1
    distinct = score.unique(rows)
    assert distinct == [rows[0], rows[2]]
    nominal = score.change(distinct, "low")
    assert nominal["displaced"] == [rows[2]["index"]]
    assert nominal["net"] == 0 and nominal["trimmed"] == -1
    assert score.change(distinct, "low", stable=True)["net"] == 1


@pytest.mark.parametrize("panel", ["development", "transfer"])
def test_saved_credit_and_role_support(panel):
    import json

    report = json.loads((score.ROOT/f"{panel}.json").read_bytes())
    rows = score.store.history.read(score.ROOT/f"{panel}.json.gz")["rows"]
    assert sum(3*len(r["results"]) for r in rows) == report["checks"]
    assert len({tuple(r["index"]) for r in rows}) == len(rows)
    for r in rows:
        assert r["index"][3] > 0
        a, b = (r["results"][k] for k in ("archive", "low"))
        assert a["grades"][0]["win"] == r["landing"]
        assert a["grades"][0]["hit"] == r["hit"]
        assert a["tape"][:live.K] == b["tape"][:live.K]
        assert a["q"][:live.K+1] == b["q"][:live.K+1]
        assert r["issued"]["low"]["checked"] == min(46, len(b["q"]))
        if r["issued"]["low"]["use"]:
            assert r["height"] >= live.TABLE
        else:
            assert a == b
        if panel == "development":
            assert r["issued"]["low"]["use"] == (
                r["issued"]["wide"]["use"] and r["height"] >= live.TABLE)
        else:
            assert set(r["results"]) == {"archive", "low"}
    for group, selected in [("all", rows), ("distinct", score.unique(rows))]:
        saved = report["groups"][group]["low"]
        assert saved["n"] == len(selected)
        assert saved["gains"] == score.change(selected, "low")
        assert saved["robust"] == score.change(selected, "low", stable=True)


def test_transfer_does_not_repeat_development_prefixes():
    import json
    from scripts.continual import low_return117_overlap as overlap

    data = json.loads((score.ROOT/"overlap.json").read_bytes())
    data.pop("cpu")
    rows = [score.store.history.read(score.ROOT/f"{p}.json.gz")["rows"]
            for p in ("development", "transfer")]
    assert data == overlap.counts(*rows)
    assert data["development_overlap"]["n"] == 0
    assert data["shared_first"]["n"]+data["single"]["n"] == len(score.unique(rows[-1]))
