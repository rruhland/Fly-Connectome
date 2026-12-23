"""Forward model and counterfactual audit, using numeric records only."""
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.travel_score import change_labels, grade, errors, initial_timing, Reversal
from scripts.continual.bounce_travel import PendingLift, Travel


def test_speculation_never_enters_the_acknowledged_history():
    bank = Travel()
    q = np.deg2rad([8,10,11,13,15])
    ref = q-.01
    with pytest.raises(ValueError):
        bank.acknowledge(ref)
    bank.observe(q,ref)
    moves = bank.paths(ref-.05,3)
    assert moves.shape==(3,60,3)
    assert moves.min()<-.5
    assert np.all(bank.paths(ref,3)==0.)
    with pytest.raises(ValueError):
        bank.observe(q,ref)
    bank.acknowledge(ref)
    with pytest.raises(ValueError,match="Discontinuous"):
        bank.observe(q,ref-.05)
    bank.observe(q,ref)
    assert not bank.q.any()
    np.testing.assert_allclose(bank.weights(),1/60)


def test_joint_response_is_separate_and_uses_loaded_origin():
    bank = Travel()
    target = np.zeros(5)
    origin = np.deg2rad([0,.9,.5,1.2,0])
    for tick in range(9):
        q = origin.copy()
        q[2] -= np.deg2rad(.4*max(0,tick-2))
        bank.observe(q,target)
        if tick<8:
            target = np.full(5,-.1)
            bank.acknowledge(target)
    predicted = (bank.weights()*bank.paths(target,3)[-1]).sum(axis=0)
    assert abs(predicted[0])<.2 and predicted[1]<-.7
    np.testing.assert_allclose(predicted[0],predicted[2])
    assert np.isfinite(bank.loss).all()


def test_prediction_starts_at_issue_and_never_trains_on_a_missing_endpoint():
    origin = np.zeros(6)
    target = np.full(6,-.03)
    rows = [dict(sampled=i/30,q=origin,ref=origin if i==0 else target,issued=target)
            for i in range(7)]
    a = grade(rows,0.)
    assert len(a)==10 and a[0]["mae"][0]==pytest.approx(a[0]["mae"][1])
    b = grade(rows[:-1],0.)
    assert [e for e in a if e["index"]+e["ticks"]<6]==b
    assert grade(rows,None)==[]
    result = errors([a,b,[]])
    assert result["3_all"]["windows"]==7 and result["3_all"]["drops"]==2
    assert "3_late" not in result
    assert result["1_late"]["windows"]==1
    assert result["1_late"]["robust"] is None


@pytest.mark.parametrize("mode",["mean","reverse","delay","zero"])
def test_label_controls_only_touch_training_labels_temporarily(mode):
    record = np.arange(30.).reshape(6,5)
    saved = record.copy()
    def observe(*_):
        np.testing.assert_array_equal(record[:5],saved[:5])
        assert np.any(record[5]!=saved[5])
    learner = SimpleNamespace(observe=observe,history=deque([record]))
    change_labels(learner,mode)
    learner.observe(2,None,None)
    np.testing.assert_array_equal(record,saved)


def test_reversal_window_ignores_initial_sag_and_only_scales_lowering():
    bank = Reversal("position")
    origin = np.deg2rad([0.,.3,1.,1.2,0.])
    target = np.zeros(5)
    for i in range(6):
        bank.observe(origin,target)
        if i<5:
            np.testing.assert_array_equal(bank.retain(target),np.ones(3))
            target = np.deg2rad([0.,0.,-.7,-2.,0.])
            bank.acknowledge(target)
    np.testing.assert_allclose(bank.retain(target),[1.,.5,0.])
    for mode in ("speed","lag","fixed","rotated","moving","forecast","pending"):
        bank.mode = mode
        keep = bank.retain(target)
        assert np.all((keep>=0.)&(keep<=1.))


def test_pending_lift_preserves_initial_commands_zeros_and_upward_requests():
    bank = PendingLift()
    ref = np.zeros(5)
    action = np.array([.2,.3,-.4,.0,-.2])
    for i in range(6):
        q = np.deg2rad([0.,1.-max(0,i-2)*.4,.6,.2,0.])
        out = bank.apply(q,ref,action)
        if i<5:
            np.testing.assert_array_equal(out,action)
        else:
            assert 0.<=out[1]<action[1]
            np.testing.assert_array_equal(out[[0,2,3,4]],action[[0,2,3,4]])
        ref = np.deg2rad([0.,-5.,-4.,-3.,0.])
        bank.acknowledge(ref)
    np.testing.assert_array_equal(bank.apply(q,ref,np.zeros(5)),np.zeros(5))


def test_timing_audit_separates_late_release_from_unresponsive_joints():
    body = SimpleNamespace(lag=.06,speeds=[0,0,0,11,0],slack=.4)
    hit = dict(ms=200,speed=0.)
    row = dict(trigger=False,hits=[hit],targets=[])
    assert initial_timing(row,body)=="no_release"
    row.update(trigger=True,targets=[[133,0,-20,-20,-10,0]])
    assert initial_timing(row,body)=="late_release"
    row["targets"].insert(0,[100,0,-20,-20,-4,0])
    assert initial_timing(row,body)=="no_early_lift"
    row["targets"][0][4] = -5
    assert initial_timing(row,body)=="requested"
    hit["speed"] = .011
    assert initial_timing(row,body)=="up"
