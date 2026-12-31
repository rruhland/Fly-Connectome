"""CL2062. Confirm pitch conservation, mechanical pairing and public replay."""
from copy import deepcopy
import json
import numpy as np
import pytest

from scripts.continual import lift_space62_report as audit
from scripts.continual.lift_space62_report import aim,fit,play,ROOT,ROLES,T


def test_exchange_is_bounded_and_conserves_sum():
    rng = np.random.default_rng(620066)
    ref = np.zeros((1024,3))
    rate = np.zeros_like(ref)
    for _ in range(48):
        old = aim.motor.bound(rng.normal(0.,9.,ref.shape),ref,rate)
        transfer = rng.integers(-4,5,(len(ref),2))
        new = aim.redistribute(old,ref,rate,transfer)
        np.testing.assert_array_equal(aim.redistribute(old,ref,rate,transfer*0),old)
        np.testing.assert_array_equal(new.sum(1),old.sum(1))
        np.testing.assert_array_equal(new,aim.motor.bound(new,ref,rate))
        assert np.max(abs(new-rate))<=4 and np.max(abs(new))<=8
        assert np.max(abs(new+ref))<=34
        ref,rate = ref+new,new


def test_exchange_cannot_use_a_saturated_wrist():
    ref = np.array([[0.,0.,34.],[0.,0.,0.]])
    rate = np.zeros_like(ref)
    old = np.zeros_like(ref)
    want = np.array([[2.,1.],[2.,1.]])
    np.testing.assert_array_equal(aim.redistribute(old,ref,rate,want),[[0.,0.,0.],[-1.,-2.,3.]])
    with pytest.raises(ValueError):
        aim.Frame(np.zeros(aim.lateral.DIM),0.,np.full(aim.DIM,np.nan))


def test_tools_preserve_incoming_flight_and_initial_geometry():
    for seed in (620100,620107,620230,620311,620802,620805):
        (a,x,s),(b,y,t) = play.setups.matched(seed,T,True)
        np.testing.assert_array_equal(s,t)
        assert a[4]==1 and b[4]!=a[4]
        np.testing.assert_array_equal(np.delete(a,4),np.delete(b,4))
        np.testing.assert_array_equal(x[:,:31],y[:,:31])
        np.testing.assert_array_equal(x[:,106:128],y[:,106:128])
        np.testing.assert_array_equal(x[:,138:],y[:,138:])
        assert not np.array_equal(x[:,128:138],y[:,128:138])


def test_no_redistribution_retains_prior_play():
    data = fit.load("pilot").take(np.arange(8))
    params = fit.practice.old.models()["learned"]
    signal = data.context[:,1]
    old = fit.practice.old.practice.play(data,params,signal,True)
    new = fit.practice.play(data,np.zeros(aim.DIM),signal,params,True)
    for i in (0,1):
        np.testing.assert_array_equal(new[i],old[i])


def test_public_replay_and_corruption():
    params = dict(steer=fit.practice.old.models()["learned"],learned=np.ones(aim.DIM))
    actor = play.Actor("learned",params)
    a,p,kernel = play.setups.matched(620100,T,False)[0]
    row,_ = play.prior.episode(p[0],kernel,play.bank.camera(a,620100,0),actor)
    row = json.loads(json.dumps(row))  # Reissue takes archived JSON records.
    witness = audit.Witness("learned",params)
    audit.previous.reissue(row,witness)
    assert audit.reserve(witness.exposures,row)["reads"]>0
    broken = deepcopy(row)
    broken["command"][row["start"]][1] += 1
    with pytest.raises(AssertionError):
        audit.previous.reissue(broken,audit.Witness("learned",params))
    broken = deepcopy(witness.exposures)
    broken[0][2][1] += 1
    with pytest.raises(AssertionError):
        audit.reserve(broken,row)


def test_practice_uses_identical_matched_batches():
    assert fit.LOCK.read_text()==fit.pins()
    data = fit.load("practice")
    with np.load(fit.weights("learned")) as a,np.load(fit.weights("current")) as b:
        np.testing.assert_array_equal(a["draw"],b["draw"])
        assert a["draw"].shape==(fit.GEN,fit.BATCH)
        ix = a["draw"].ravel()
        np.testing.assert_array_equal(ix[::2]+play.setups.COUNT,ix[1::2])
        np.testing.assert_array_equal(data.params[ix[::2],115:121],data.params[ix[1::2],115:121])
        np.testing.assert_array_equal(data.law[ix[::2]],data.law[ix[1::2]])


def test_replay_coverage_and_ordered_inclusion():
    data = json.loads((ROOT/"summary.json").read_text())
    panels = data["panels"]
    assert sorted(panels)==sorted(play.PRIMARY+(play.SHIFT if play.extend() else ()))
    for body,panel in panels.items():
        n = 32 if body=="fresh" else 8
        assert panel["verified"]==n*len(ROLES)*T*play.live.s.STEPS
        for k,r in panel["stages"]["later"].items():
            assert r["n"]==sum(r["reasons"].values())==n*(T-1)
            assert r["combined50"][2]<=r["combined"][2]<=r["power"][2]
            reserve = panel["reserves"][k]["later"]
            assert reserve["changed"]<=reserve["either"]<=reserve["reads"]
            if k!="learned":
                c = panel["comparison"]["later"][k]["combined"]
                assert c["omitted"]==c["net"]-max(0,max(c["rooms"]))
                assert len(c["rooms"])==(n//2 if body=="fresh" else n)


def test_paired_counts_are_on_identical_releases():
    data = json.loads((ROOT/"report-fresh.json").read_text())
    for k,values in data["pairs"]["later"].items():
        for key,q in values.items():
            assert q["offered"]==16*(T-1)
            total = np.array(data["stages"]["later"][k][key][1:5])
            np.testing.assert_array_equal(total,np.array(q["one"])+q["other"])
            np.testing.assert_array_equal(total,np.array(q["both"])+q["either"])
            np.testing.assert_array_equal(q["modes_differ"],np.array(q["either"])-q["both"])


def test_first_change_preserves_sum_before_trajectories_separate():
    panels = json.loads((ROOT/"summary.json").read_text())["panels"]
    for panel in panels.values():
        first = panel["propagation"]["first"]
        assert first["change"]["n"]>0
        assert first["change"]["different"]==[0,0]
        for stage in panel["propagation"].values():
            assert stage["plus_three"]["n"]<=stage["plus_one"]["n"]<=stage["change"]["n"]
            assert stage["third"]["n"]<=stage["second"]["n"]<=stage["offers"]


def test_shared_timing_denominators():
    timing = json.loads((ROOT/"timing.json").read_text())["encounters"]
    cap = 16*(T-1)
    for n in ("2","3","4"):
        score = timing[n]
        assert 0<=score["retained"]<=cap<=score["offered"]==16*(T-1)
        cap = score["retained"]
        for v in score["metrics"].values():
            assert 0<=v["over_one_frame"]<=cap
            assert 0<=v["earlier_command_difference"]<=cap
            assert np.all(np.abs(v["signed"])<=np.array(v["absolute"])+1.e-8)
