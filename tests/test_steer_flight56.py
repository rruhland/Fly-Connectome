"""Check mirrored support, first-step equivalence, public reissue and transfer."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import steer_flight56_report as audit
from scripts.continual.steer_flight56_report import play,fit,ROOT,delivery,bank,T,ROLES,BODIES
from scripts.continual.steer_flight56_transfer import aim,setups


def test_matched_worlds_preserve_all_releases():
    for seed in (560100,560103,560255,560801):
        (a,x,arm),(b,y,other) = setups.matched(seed,T,True)
        np.testing.assert_array_equal(arm,other)
        np.testing.assert_array_equal(a[2:4],-b[2:4])
        np.testing.assert_array_equal(x[:,115:121],y[:,115:121])
        np.testing.assert_array_equal(x[:,:106],y[:,:106])
        np.testing.assert_array_equal(x[:,138],-y[:,138])
        np.testing.assert_array_equal(x[:,108],-y[:,108])
        assert np.ptp(x[:,116])>0.


def test_same_development_budget_and_symmetric_samples():
    assert fit.LOCK.read_text()==fit.pins()
    data = setups.load("practice")
    other = setups.load("screen")
    assert not np.intersect1d(data.seed,other.seed).size
    with np.load(fit.weights("learned")) as a,np.load(fit.weights("current")) as b:
        np.testing.assert_array_equal(a["draw"],b["draw"])
        assert a["draw"].shape==(fit.GEN,fit.BATCH)
        for idx in a["draw"]:
            np.testing.assert_array_equal(data.params[idx[::2],115:121],data.params[idx[1::2],115:121])
            np.testing.assert_array_equal(data.law[idx[::2]],data.law[idx[1::2]])
            np.testing.assert_array_equal(data.params[idx[::2],108],-data.params[idx[1::2],108])


def test_zero_reproduces_previous_commands_and_bounds():
    data = setups.load("pilot").take(np.arange(16))
    practice = fit.practice
    baseline = practice.previous.play(data,np.zeros(bank.policy.DIM),data.context,True)
    result,tape,_ = practice.play(data,np.zeros(aim.DIM),data.context[:,1],True)
    np.testing.assert_array_equal(baseline[0],result[:,:8])
    np.testing.assert_array_equal(baseline[1],tape)
    with pytest.raises(ValueError):
        aim.Frame(np.zeros(aim.DIM),np.nan)
    with pytest.raises(ValueError):
        aim.Frame(np.ones(aim.DIM),3.)


def test_direction_assignment_never_substitutes_absent_evidence():
    observations = [dict(drift=.3,quality=.8),dict(drift=-.2,quality=.4),None,dict(drift=-.1,quality=.7)]
    for i in range(4):
        for key in ROLES:
            r,donor = play.assignment(key,i,observations)
            if key=="swapped" and i<2:
                assert donor==1-i
                assert r["drift"]==observations[donor]["drift"]
                assert r["quality"]==observations[i]["quality"]
            else:
                assert r==observations[i] and donor is None


def test_common_first_offer_and_reissued_feedback():
    observed = delivery.read(play.path("same"))
    assert all(len({observed["histories"][k][i][0]["row"] for k in ROLES[2:]})==1 for i in range(8))
    params = fit.models()
    row = observed["rows"][observed["histories"]["learned"][0][0]["row"]]
    audit.reissue(row,play.Actor("learned",params))
    for mode in ("motion","future"):
        faulty = deepcopy(row)
        if mode=="motion":
            faulty["command"][row["start"]][1] += 1.
        else:
            faulty["log"][0][4][0]["processed"] = 1.
        with pytest.raises(AssertionError):
            audit.reissue(faulty,play.Actor("learned",params))


def test_all_offers_and_correct_omission_groups():
    data = json.loads((ROOT/"summary.json").read_text())
    for key in BODIES:
        result = data["panels"][key]
        rooms = 32 if key=="fresh" else 8
        assert result["verified"]==rooms*len(ROLES)*T*bank.live.s.STEPS
        for k,g in result["stages"]["later"].items():
            assert g["n"]==sum(g["reasons"].values())==rooms*(T-1)
            assert g["combined50"][2]<=g["combined"][2]<=g["power"][2]
            if k!="learned":
                d = result["comparison"]["later"][k]["combined"]
                assert len(d["rooms"])==(rooms//2 if key=="fresh" else rooms)
                assert d["omitted"]==d["net"]-max(0,max(d["rooms"]))


def test_secondary_subsets_preserve_denominators():
    contacts = json.loads((ROOT/"contacts.json").read_text())["contacts"]
    cap = setups.SPLITS["fresh"][1]*(T-1)
    for i in ("1","2","3"):
        assert contacts[i]["offered"]==setups.SPLITS["fresh"][1]*(T-1)
        assert 0<=contacts[i]["retained"]<=cap
        cap = contacts[i]["retained"]
    motion = json.loads((ROOT/"stop.json").read_text())["data"]
    report = json.loads((ROOT/"summary.json").read_text())["panels"]
    for k in BODIES:
        panel = report[k]
        subset = motion[k]
        assert subset["active"]["n"]==panel["stages"]["later"]["learned"]["active"]
        assert subset["matched"]["n"]==panel["comparison"]["later"]["ordinary"]["movement"]["matched"]
        for row in subset.values():
            assert 0<=row["lower"]<=row["n"]<=subset["active"]["n"]
