import numpy as np
import pytest

from scripts.continual import rebound_drive as model, rebound_drive_score as score


def timeline():
    for j in range(24):
        r = dict(time=.6+j*.007,incoming=-1.-j*.03)
        yield dict(effect=dict(n=int(j>=3),request=r,ratio=.61),obs=dict(now=j/30))


def test_early_readout_is_causal():
    items = list(timeline())
    j,clock = model.clock(items)
    assert j==3
    assert (np.diff(clock[:,0])>=1/12-1.e-10).all() and (np.diff(clock[:,0])<=1/8+1.e-10).all()
    for k in range(j+1,len(items)):
        np.testing.assert_array_equal(model.clock(items[:k])[1],clock[:k-j])
    assert model.clock(items[:j])[0] is None


def test_opposing_modes():
    phases = np.array([[0,8,1],[1,8,1],[2,8,1]],float)
    x,y,z = [model.basis(phases,k) for k in ("alternate","common","removed")]
    assert np.allclose(x[0,:,6],-x[1,:,6]) and np.allclose(x[0,:,6],x[2,:,6])
    assert np.allclose(y[0,:,6],y[1,:,6])
    assert (z[:,:,6:8]==0.).all()
    assert np.allclose(x[:,:,6:8].sum(1),0)
    with pytest.raises(ValueError):
        model.basis(phases,"other")


def test_preserves_limits_and_history():
    x = np.ones((24,35))
    j,clock = model.clock(list(timeline()))
    b = model.basis(clock,"alternate")
    u, = model.control(x,j,b,np.ones((1,model.N)))
    np.testing.assert_array_equal(u[:j],x[:j])
    np.testing.assert_array_equal(u[:,:2],x[:,:2])
    np.testing.assert_array_equal(model.control(x,None,None,np.ones((1,model.N)))[0],x)
    with pytest.raises(ValueError):
        model.control(x,j,b,np.ones((1,21)))


def test_independent_mechanical_replay():
    a = score.pair.read(score.fit.CACHE)
    b = score.pair.read(score.RESULT)
    assert len(a["bank"])==96 and len(b["rows"])==48
    for x,y in zip(a["bank"][48:],b["rows"],strict=True):
        assert x["seed"]==y["seed"]
        assert x["phases"]==y["landing"]["phases"]


def test_alternating_motion_has_authority():
    d = score.pair.read(score.RESULT)
    assert sum(r["removed"]["diff"]>0 for r in d["rows"])==41
    assert all(r["removed"]["n"]==r["alternate"]["n"] for r in d["rows"])
    assert [d["stats"]["both"][k]["n"] for k in score.ROLES]==[73,70,70,70,70,73]
