"""CL2006. Warning causality, preparation and paired native results."""
import json

import numpy as np
import pytest

from scripts.continual import rival_reserve as reserve, rival_reserve_once as once
from scripts.continual import rival_reserve_score as audit
from scripts.continual.rival_reserve_score import trial, native


def test_gate_only_uses_outgoing_packet_and_hint():
    x, hint = [.01, -.8, 1.6, -.4, 2.12, 1.15], [-.13, 1.05, .44]
    assert reserve.warning(x, hint)
    assert not reserve.warning(None, hint) and not reserve.warning(x, None)
    for axis, bound in ((2, 1.5), (3, .8), (3, -.8), (4, 1.6), (4, 2.4), (5, 1.)):
        changed = x.copy()
        changed[axis] = bound
        assert not reserve.warning(changed, hint)
    assert not reserve.warning(x, [.30, 1.1])
    assert not reserve.warning(x, [-.20, 1.17])


def test_stance_uses_both_sides_and_stops():
    keys = np.array([[.1, 1.19], [-.1, 1.19], [.28, 1.19]])
    codes = np.array([[1.]*5+[.1]*5, [-1.]*5+[.1]*5, [10.]*10])
    stance = trial.fit.stance(keys, codes)
    np.testing.assert_allclose(stance, -.4, atol=1.e-12)
    with pytest.raises(ValueError):
        trial.fit.stance(keys[2:], codes[2:])
    limits = np.array([[.087]*5, [-2.]*5, [2.]*5])
    previous = np.ones(5)*.65
    rates, final = trial.precursor(stance, limits, np.zeros(5), previous, 60)
    assert np.abs(rates).max() <= .8
    assert np.max(abs(np.diff(np.vstack([previous, rates]), axis=0))) <= .2000000000001
    np.testing.assert_allclose(final, stance, atol=1.e-12)
    np.testing.assert_allclose(rates[-1], 0., atol=1.e-12)


def test_rejoin_removes_offset_when_feasible():
    step = np.ones(5)*.087
    limits = np.array([step, -2.*np.ones(5), 2.*np.ones(5)])
    ref, prior = np.ones(5)*.28, np.zeros(5)
    actor = reserve.Rejoin([0., 1., .45], ref, prior, limits)
    for i in range(35):
        u = actor.issue(i, ref, np.zeros(5))
        assert np.max(abs(u)) <= .8
        ref += step*u
    np.testing.assert_allclose(ref, prior, atol=1.e-12)


def test_rejected_revision_consumed_only_once(monkeypatch):
    limits = np.array([[.087]*5, [-2.]*5, [2.]*5])
    stance, bank = trial.fit.load(set())
    x = np.array([.10, 1.15, .42, .1, -3., .3])
    monkeypatch.setattr(reserve.late.rear, "renewed",
                        lambda history: (7, x-[0., .2, 0., 0., 0., 0.]) if len(history) >= 8 else None)
    actor = once.Once(reserve.drive(bank, limits, x, stance, "fast"))
    initial = reserve.drive(bank, limits, x, stance, "initial")
    for k in range(46):
        np.testing.assert_array_equal(actor.issue(k, stance, stance, None),
                                      initial.issue(k, stance, stance, None))
    assert not actor.drive.revise and actor.drive.revision is None


def test_preserved_development_and_transfer():
    files = set()
    assert trial.selected(files) == "fast"
    earlier = native.read(trial.PRACTICE)
    assert trial.rank(earlier["rows"], "fast") == [2, 2, -4]
    assert trial.rank(earlier["rows"], "early") == [1, 1, -4]
    for transfer in (False, True):
        panel = native.read(trial.TRANSFER if transfer else trial.PRACTICE)
        for row in panel["rows"]:
            records = row["results"]
            if not row["eligible"]:
                assert records["stock"] == records["late"]
            else:
                assert records["stock"]["pre"] == records["late"]["pre"]
            if not transfer:
                assert records["initial"]["pre"] == records["early"]["pre"] == records["fast"]["pre"]


def test_full_score_and_pins():
    report = audit.analyze()
    stored = json.loads(audit.OUT.read_bytes())
    assert report.pop("cpu") > 0 and stored.pop("cpu") > 0
    assert report == stored and report["checks"] == 618
    earlier, later = report["development"], report["transfer"]
    assert (earlier["n"], earlier["triggered"], earlier["targets"]) == (181, 11, 7)
    assert (later["n"], later["triggered"], later["targets"]) == (139, 8, 2)
    assert earlier["totals"]["fast"]["stable_gains"] == 6
    assert later["totals"]["fast"]["stable_gains"] == 0
    assert later["totals"]["continued"]["stable_gains"] == 1
    assert len(later["totals"]["fast"]["displaced"]) == 2
    assert not sum(v["stops"] for p in (earlier, later) for v in p["totals"].values())
