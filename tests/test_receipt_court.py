import json

import numpy as np
import pytest

from scripts.continual import receipt_court_score as score
from scripts.continual.receipt_court_score import study,fit
from scripts.continual.receipt_court_fit import sim


def kernels():
    return {k:np.asarray(x) for k,x in fit.read(fit.FIT)["kernels"].items()}


def test_saturating_and_split_model_agree_with_scalar():
    model=sim.bank(set())
    v=np.random.default_rng(7543).integers(-6,7,(36,3)).cumsum(0)
    v=np.vstack([v,np.tile(v[-1],(22,1))])
    model.observe([(.01,[4,-5,0])],.041,[3,-6,0])
    clock=np.arange(len(v)+1)/30.
    y=fit.chronological(model,(clock,clock[:-1]+.0075,None,v))
    arm=sim.Actuator(sim.kernel(model))
    for step,target in zip(v,y,strict=True):
        predicted=arm.issue(step[None])[0]
        np.testing.assert_allclose(predicted,target,atol=2.e-11,rtol=0.)
    np.testing.assert_allclose(predicted,v[-1]*np.array(model.weights)[:,8],atol=1.e-12)


def test_unidentified_direction_is_real():
    a=kernels()
    rows=np.stack([a[k] for k in fit.CHOICES])
    with_negative=sim.Actuator(rows)
    with_positive=sim.Actuator(rows)
    for step in (-5.,-15.,-2.,5.,20.,0.):
        y=with_negative.issue(np.full((3,3),step))
        np.testing.assert_array_equal(y,np.repeat(y[:1],3,0))
    z=with_positive.issue(np.full((3,3),5.))
    assert np.max(abs(z[1]-z[2]))>1.
    for _ in range(12):
        z=with_positive.issue(np.full((3,3),5.))
    np.testing.assert_allclose(z,np.repeat(z[:1],3,0),atol=1.e-12)


def test_independent_blade_motion_and_hold():
    law=kernels()["same"]
    p=study.environment(1).p[:3]
    actor=sim.Court(p,law)
    y=np.zeros((3,24,5))
    y[1:,3:,1:4]=6
    y[2,6:,2]=-4
    values=actor.advance(y,dense=True)
    other=sim.Court(p,law)
    prefix=other.advance(y[:,:5],dense=True)
    result=np.stack([other.step(one,dense=True) for one in y[:,5:].transpose(1,0,2)],axis=1)
    np.testing.assert_array_equal(values,np.concatenate([prefix,result],axis=1))
    assert np.ptp(values[1,4:10,-1,2])>2.
    assert abs(values[2,12,-1,3]-values[1,12,-1,3])>3.
    assert abs(values[0,:,:,2:5]).max()<1.e-10


def test_limits_and_duplicate_disturbance():
    law=kernels()["same"]
    p=study.environment(0).p[0].copy()
    p[106]=1
    with pytest.raises(ValueError):
        sim.Court(p,law)
    p[106]=0.
    actor=sim.Court(p,law)
    with pytest.raises(ValueError):
        actor.step([[1,1,0,0,0]])
    with pytest.raises(ValueError):
        actor.advance(np.zeros((2,1,5)))
    with pytest.raises(ValueError):
        actor.step(np.full((1,5),np.nan))
    law[1,0,-1]+=1.
    with pytest.raises(ValueError):
        sim.Actuator(law)


def test_real_observations_and_independent_timing():
    f=fit.read(fit.FIT)
    old=f["predicted"]
    assert len(old["receipt"])==8
    assert old["same"]==old["early"]==old["late"]
    assert f["stats"]["signed"]["mae"]<f["stats"]["same"]["mae"]<f["stats"]["table"]["mae"]
    assert f["stats"]["same"]["mae"]==pytest.approx(2.36970491)


def test_first_trajectory_and_carry_reissue():
    record=fit.read(fit.ROOT/"desk-1.json.gz")
    actor=study.active.prior.player("curve")
    room=study.environment(1)
    for j,old in enumerate(record["histories"]["same_carry"][:2]):
        out=study.play(room,j,kernels()["same"],actor)
        for k in ("q","hits","command","active","strict","power","reading","state"):
            assert old[k]==json.loads(json.dumps(out[k]))
        actor=study.active.prior.advance(actor,out)
        assert actor.save()==old["after"]


def test_archive_has_no_intervention_before_announced_change():
    records=[fit.read(fit.ROOT/f"desk-{i}.json.gz") for i in range(8)]
    for g in records:
        for name in ("early","late"):
            history=g["histories"]
            assert history[name+"_change"][:2]==history["same_carry"][:2]
            assert history[name+"_carry"][0]["command"]==history[name+"_frozen"][0]["command"]
    result=json.loads(score.OUT.read_bytes())
    assert result["policies"]==score.results(records)
