"""CL436 public decision boundaries, scoring costs and archive replication."""
from copy import deepcopy
import json
import numpy as np
import pytest

from scripts.continual import exit_warning as screen


def evidence():
    return json.loads((screen.ROOT/"results.json").read_bytes())


def test_missing_exits_and_late_attempts_still_cost_a_fault():
    row = dict(win=False, contact=True, lead=2, label=None,
               predictions={role: dict(alert=True, direction="long") for role in screen.ROLES})
    stats = screen.assess([row, dict(row, label=dict(xy=[0., 2.]), lead=-1),
                           dict(row, contact=False, lead=None)])
    assert stats["faults"] == 2 and stats["misses"] == 1 and stats["late"] == 1
    assert stats["unreadable"] == [0, 1, 1]
    assert stats["stats"]["full"] == dict(false=0, detected=2, correct=0, misses_warned=1)


def test_optical_label_requires_two_consecutive_outbound_readings():
    x = [0., -1., 1.1, 0., 3., 1.]
    assert screen.landing([x, None, x]) is None
    assert screen.landing([x, x])["offset"] == 1
    assert screen.direction([1.1, 1.2]) == "right"
    assert screen.direction([0., -.1]) == "short"


def test_training_separation_and_no_test_outcome_use():
    records = evidence()["rows"]
    train, held = records["ordinary"], records["queued"]
    with pytest.raises(AssertionError):
        screen.evaluate(train, held+[train[0]])
    blind = deepcopy(held)
    for row in blind:
        for field in ("label", "win", "contact", "lead", "low", "predictions"):
            del row[field]
    screen.evaluate(train, blind)
    for actual, expected in zip(blind, held, strict=True):
        for role, p in actual["predictions"].items():
            target = expected["predictions"][role]
            assert (p["direction"], p["alert"]) == (target["direction"], target["alert"])
            np.testing.assert_allclose(p["xy"], target["xy"], rtol=0, atol=1e-10)


def test_archive_and_prefix_audit():
    old = evidence()
    current = screen.report()
    assert current["panels"].keys() == old["panels"].keys()
    for name, rows in current["rows"].items():
        assert screen.summarize(rows) == screen.summarize(old["rows"][name])
        for r in rows:
            assert r["cue"]+6 == r["decision"] < r["divergence"] == r["cue"]+7
            assert r["lead"] is None or r["lead"] >= 7-1e-8
            assert not r["label"] or r["label"]["tick"] > r["divergence"]
    audit = json.loads((screen.ROOT/"reissue.json").read_bytes())
    assert sum(audit["commands"].values()) == 14681
    for record in (old, audit):
        assert all(screen.digest(k) == v for k, v in record["pins"].items())
    assert not current["passed"] and current["feeds"] == 41
