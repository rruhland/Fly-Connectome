"""Public-memory and independent score checks for CL2032."""
from dataclasses import replace
from types import SimpleNamespace
import json
import numpy as np
import pytest
from scripts.continual import lateral_memory32 as motor
from scripts.continual import lateral_memory32_trial as trial
from scripts.continual import lateral_memory32_panel as panel
from scripts.continual import field_receipts as stream


def test_two_sided_guard_and_units():
    record = SimpleNamespace(arcs=[(),(1.5,.60,.65,.4,.06,1.)])
    points = [(.4+t,(.02 if t<0. else .09)*t) for t in np.r_[-.13,-.08,-.03,.02,.07,.12]]
    signal = motor.evidence(points,record)
    np.testing.assert_allclose([signal["before"][0],signal["after"][0],signal["jump"]],[.02,.09,2.4])
    assert motor.evidence(points,None) is None
    assert motor.evidence(points[:-1],record) is None
    assert motor.evidence(points[1:],record) is None
    assert motor.evidence(points[::-1],record) is None
    assert motor.evidence(points+[(.54,np.nan)],record) is None
    record.arcs[1] = (1.5,.6,0.,.4,.06,1.)
    assert motor.evidence(points,record) is None


def test_reject_late_frame_and_failed_receipt():
    q = (0.,)*5
    frame = stream.Frame(.01,.02,(310.,220.),(325.,178.,18.),None,None,None,False,None)
    obs = stream.Observation(.03,None,q,q,q,None,(320.,220.,76.),(frame,),False,False,True)
    receipt = stream.Receipt(q,.045,False,True,False,False,True)
    req = SimpleNamespace(ended=False,enabled=False)
    trace = motor.Trace()
    trace.observe(obs,req,receipt)
    np.testing.assert_allclose(trace.horizontal(),[[.01,.005]])
    for item,ack in ((replace(obs,frames=(replace(frame,processed=.04),)),receipt),
                     (obs,replace(receipt,valid=False)),(obs,replace(receipt,ack=.081))):
        fresh = motor.Trace()
        fresh.observe(item,req,ack)
        assert fresh.horizontal()==[] and fresh.reading() is None


def test_memory_respects_trust_and_bounds():
    memory = motor.Memory(motor.CANDIDATES["drift"])
    example = dict(before=(.04,),after=(.17,),jump=1.3,quality=.55)
    memory.update(None)
    assert memory.value==0.
    memory.update(example)
    np.testing.assert_array_equal(memory.adjustment([.62,0.,0.,0.]),np.zeros(3))
    assert memory.value<0.
    for _ in range(50):
        memory.update(example)
    assert memory.value==-16.
    assert abs(memory.adjustment([.75,0.,0.,1.])).sum()<=16.
    with pytest.raises(ValueError):
        motor.Frame([0.,0.,17.])


def test_zero_memory_matches_stock():
    import cv2
    cv2.setNumThreads(1)
    roster = trial.roster(203210,2,4)
    agent = trial.live.prior.player("curve")
    for i in range(2):
        scene = roster["camera"][i]
        shifted = roster["shifted"][i]
        p = roster["params"][i][0]
        empty = trial.live.render.empty(p,scene,scene,shifted)
        args = p,scene,scene,shifted,empty,agent.weights(),agent.estimate().values()
        stock,reading = trial.baseline.trial(*args,None)
        fresh,updated = trial.trial(*args,np.zeros(3),0.)
        assert all(stock[k]==fresh[k] for k in stock if k!="side")
        assert updated==reading


def test_clearance_is_simultaneous_and_expires():
    c = trial.c
    a = np.zeros((1,22,26))
    a[:,:,c.LIVE] = 1.
    a[:,:,11] = 1.
    a[0,[0,2],c.CLOSING] = 1.
    a[0,2,c.LIFT] = .09
    a[0,:,14] = .026
    a[0,3,14] += .053
    a[0,3,8] += .022
    a[0,4,14] += .033
    a[0,4,8] -= .021
    r = dict(end=1,power=1,strict=1)
    assert trial.score(a,r)["both"]==0
    a[0,3,8] = .004
    assert trial.score(a,r)["both"]==1 and trial.score(a,r)["both50"]==0
    assert trial.score(a,dict(r,end=0))["both"]==0


def test_locked_panel_and_effects():
    assert panel.pins()==panel.LOCK.read_text()
    report = json.loads((trial.ROOT/"summary.json").read_text())["stats"]
    scores = report["combined"]["scores"]
    assert set(scores)==set(panel.MODES)
    assert all(x["n"]==480 for x in scores.values())
    assert scores["drift"]["both"]["runs"]==[266,144,75,33,0]
    assert scores["prior"]["both"]["runs"]==[261,140,62,29,0]
    assert report["combined"]["changes"]["both"]["prior"]["3"]["loss"]==6
