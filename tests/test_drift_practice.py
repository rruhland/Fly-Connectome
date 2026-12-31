"""CL1983. Check that the second drop uses only earlier optical evidence."""
import gzip
import json
import numpy as np
import pytest
from scripts.continual import drift_practice as change,drift_practice_rate as motor
from scripts.continual import drift_practice_pair as pair


def test_missing_evidence_zeroes_response():
    x=np.tile(np.arange(16)*.013,(3,1))
    gap=np.ones_like(x)*.09
    gap[:,4]=.070
    live=np.ones_like(x,bool)
    x[1,7]=np.nan
    live[2,:]=False
    s,seen=motor.index(gap,x,live)
    np.testing.assert_array_equal(s,[1.5,0.,0.])
    np.testing.assert_array_equal(seen,[True,False,False])
    x[:,11:]=1.e3
    np.testing.assert_array_equal(motor.index(gap,x,live)[0],s)
    assert not motor.index(gap[:,:6],x[:,:6],live[:,:6])[1].any()
    with pytest.raises(ValueError):
        motor.index(gap,x[:,:4],live)


def test_earlier_images_do_not_reveal_unseen_labels():
    e=[[.1,0.,True,True] for _ in range(13)]
    e[3]=[.04,.013,True,True]
    e[6]=[.07,-.009,True,True]
    signal,seen=pair.optical(e)
    assert seen and signal==pytest.approx(-1.)
    e[3][-1]=False
    assert pair.optical(e)==(0.,False)


def test_global_pitch_budget_and_nonball_preparation():
    z=np.zeros((2,3))
    target=np.array([[-20,1,19],[20,20,-20]])
    profile=change.incline(z,target)
    np.testing.assert_array_equal(profile[:,-1],target)
    pair.pilot.safe(profile,np.ones(profile.shape[:2],bool),z)
    with pytest.raises(ValueError):
        change.incline(z,target,8)
    w=np.ones((2,motor.rates.DIM))*100.
    dx=motor.response(w,target,np.ones_like(z)*33,z,z,z,np.ones(2),np.ones(2))
    assert (dx<=1).all() and (dx>=-4).all()


def test_only_the_admitted_outputs_change():
    p=np.ones(motor.DIM)
    r=np.array([-1.,0.,1.])
    for k in ("static","fixed","feedback","posture"):
        w,d=motor.select(p,r,k)
        assert np.array_equal(w[0],w[2])==(k in ("static","fixed"))
        assert np.array_equal(d[0],d[2])==(k!="posture")
        if k=="fixed":
            assert (d==2).all()
    with pytest.raises(ValueError):
        motor.select(p,r,"bad")


@pytest.mark.parametrize("mode,count",[("proxy",96),("mjpg",8)])
@pytest.mark.parametrize("n",[0,1])
def test_all_second_attempts_scored_even_without_trigger(mode,n,count):
    p=pair.ROOT/f"{mode}-{n}.json.gz"
    with gzip.open(p) as f:
        data=json.load(f)
    rows=data["rows"]
    weights=np.load(pair.train.path("posture"))["weights"]
    for k,r in rows.items():
        assert len(r)==count
        assert sum(a["power"] for a in r)==data["summary"]["all"][k]["powers"]
        for row in r:
            assert row["travel"]<=34
    for first,adapt,reset in zip(rows["first"],rows["posture"],rows["posture_reset"],strict=True):
        s,seen=pair.optical(first["evidence"])
        assert (s,seen)==(first["signal"],first["seen"])
        _,d=motor.select(weights,np.array([s]),"posture")
        np.testing.assert_array_equal(adapt["bias"],d[0])
        assert not np.any(reset["bias"])
        if not seen:
            assert adapt["commands"]==reset["commands"]
