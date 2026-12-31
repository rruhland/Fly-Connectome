"""Tests of earlier-history coverage, activation, transfer and chronology in CL2052."""
from copy import deepcopy
import json
import numpy as np
import pytest

from scripts.continual import adaptive_drift52_report as report
from scripts.continual.adaptive_drift52_report import ROOT,play,policy,bank,fit,delivery,live


def test_no_observation_no_adjustment_and_no_fabricated_updates():
    mem = policy.Memory()
    mem.add(None)
    assert mem.snapshot()==[0,0.,[0.,0.,0.]]
    with pytest.raises(ValueError):
        mem.add(dict(quality=.5,drift=np.nan,ratio=.6,lag=.2))
    gain = policy.gains(np.ones(policy.DIM),mem.state())
    assert not gain.any()
    row = dict(quality=.5,drift=.025,ratio=.62,lag=-.8)
    mem.add(row)
    first = mem.snapshot()
    mem.add(None)
    assert mem.snapshot()==first and mem.state()[1]>0.


def test_discounted_drift_exchanges_are_between_distinct_usable_setups():
    records = [None,{"drift":-.1},None,{"drift":.1},{"drift":.05}]
    mapping = play.assign(records)
    assert set(mapping)==set(mapping.values())=={1,3,4}
    assert all(i!=j for i,j in mapping.items())
    assert not play.assign([None,records[1]])


def test_practice_is_separate_and_zero_adaptation_does_not_shift_rates():
    data,other = bank.load("develop"),bank.load("screen")
    assert not np.intersect1d(data.seed,other.seed).size
    assert fit.LOCK.read_text()==fit.pins()
    with np.load(fit.WEIGHTS) as f:
        assert f["draws"].shape==(fit.GENERATIONS,fit.BATCH)
        assert np.all(data.context[f["draws"],0]>0)
        params = f["params"]
    held = other.take(np.arange(8))
    x = fit.play(held,params,held.context*0.,trace=True)
    y = fit.play(held,params*0.,held.context,trace=True)
    np.testing.assert_array_equal(x[1],y[1])
    q = delivery.sim.Court(held.params,held.law).advance(x[1][:,1:],dense=True)
    np.testing.assert_array_equal(x[2][0],q)


@pytest.fixture(scope="module")
def panel():
    return delivery.read(play.path("same"))


def test_public_reissue_checks_feedback_and_causal_images(panel):
    row = panel["rows"][panel["histories"]["learned"][0][0]["row"]]
    fit_params = np.load(fit.WEIGHTS)["params"]
    def verify(r):
        report.reissue(r,live.prior.player("curve"),fit_params,np.zeros(policy.CONTEXT))
    verify(row)
    for key in ("future","feedback","false_reading"):
        r = deepcopy(row)
        if key=="future":
            r["log"][0][4][0]["processed"] = 1.
        elif key=="feedback":
            r["log"][0][1][2] += .003
        else:
            r["record"]["drift"] = 2.
        with pytest.raises(AssertionError):
            verify(r)


def test_empty_and_frozen_controls(panel):
    for i in range(8):
        initial = {rows[i][0]["row"] for rows in panel["histories"].values()}
        assert len(initial)==1
        frozen = panel["histories"]["frozen"][i]
        assert all(h["before"]==frozen[0]["before"]==h["after"] for h in frozen)
        for key in ("ordinary","frozen","zero_lateral"):
            assert all(h["signal"][1]==0. for h in panel["histories"][key][i])
        for h in panel["histories"]["shuffled"][i]:
            assert h["source"]!=i


def test_lockstep_real_like_and_new_settings():
    summary = json.loads((ROOT/"summary.json").read_text())
    assert summary["fresh"]==report.permits()
    expected = set(play.BODIES)|({"fresh"} if summary["fresh"] else set())
    assert set(summary["panels"])==expected
    for body,t in summary["panels"].items():
        n = 192 if body=="fresh" else 64
        assert t["verified"]==n*len(play.ROLES)*live.s.STEPS
        for row in t["phases"]["all"].values():
            assert row["n"]==n==sum(row["reasons"].values())
            assert row["combined50"][2]<=row["combined"][2]<=row["power"][2]
            assert row["trace"]<=row["active"]
