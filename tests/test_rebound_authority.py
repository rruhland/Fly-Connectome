import numpy as np
import pytest
from scripts.continual import rebound_authority as library,rebound_choice as selection
from scripts.continual import exposure_clock,guarded_exposure as timed,clock_transfer,clock_controls


def test_reversal_is_causal_and_needs_consecutive_incoming_samples():
    x = [0.,-.7,.85,0.,-4.,1.]
    trail = [[*x[:5],-1.],x,None,x,x]
    assert library.reversal(trail[:-1]) is None
    assert library.reversal(trail)[0]==4
    assert library.reversal(trail[:3]+[[0.,-.7,.8,0.,4.,1.],x,x]) is None
    assert library.reversal([x]*8) is None


def test_displacement_axes_have_expected_principal_variance():
    rng = np.random.default_rng(515)
    keys = np.ones((32,7))
    y = rng.normal(size=(32,20,5))
    d = library.modes((keys,y),keys[0])
    paths = np.cumsum(d,axis=1).reshape(4,-1)
    v = np.cumsum(y-y.mean(0),axis=1).reshape(32,-1)
    expect = np.linalg.svd(v,compute_uv=False)**2/31
    np.testing.assert_allclose(paths@paths.T,np.diag(expect[:4]),atol=1.e-10)


def test_issued_prefix_unchanged_and_small_deltas_reconciled():
    d = np.full((3,46,5),.01)
    u = np.full((46,5),.03)
    out = library.apply(u,d,15,28.)
    assert (out[:,:15]==u[:15]).all()
    np.testing.assert_allclose(out.sum(1),(u+d).sum(1))
    assert (library.apply(u,d,28,28.)==u).all()
    assert abs(library.apply(u,d*1000,15,28.)).max()==.8


def test_credit_tracks_observed_actions_only_and_matches_ridge():
    model = selection.Memory(3)
    x = np.random.default_rng(518).normal(size=(7,3))
    y = np.arange(len(x))%2==0
    for f,won in zip(x,y):
        model.learn(f,[2],[won])
    np.testing.assert_allclose(model.coef[2],np.linalg.solve(x.T@x+np.eye(3),x.T@(y-.5)))
    assert not np.delete(model.coef,2,axis=0).any()


class Recorder:
    def update(self,tick,x,plane):
        return tick


def test_stamp_uses_exposure_even_when_fractional():
    base = 20000000000000000
    stamp = base+103000000
    camera = timed.Stamped(Recorder(),base,{10:(stamp+52000000,stamp,[])})
    assert camera.update(9,[],1.)==pytest.approx(6.18)
    assert camera.update(10,None,1.) is None
    with pytest.raises(ValueError):
        camera.update(7,[],1.)
    for i in range(0,350,2):
        assert timed.exposure_tick(base+timed.shadow.clock(i),base)==i
        assert exposure_clock.Exposure(Recorder()).update(i+3,[],.5)==i
    with pytest.raises(ValueError):
        exposure_clock.Exposure(Recorder()).update(10,[],.5)


def test_new_drop_conditions_and_handles():
    releases = [clock_transfer.condition(i) for i in range(4)]
    assert releases[0][0]==releases[2][0]!=releases[3][0]==releases[1][0]
    assert releases[0][1]!=releases[2][1]
    assert clock_controls.condition(0)[0][0][:2]==(0.,0.)
    assert clock_controls.condition(4)[0][0][:2]==(-.008,.006)
    assert clock_controls.condition(3)[0]==clock_controls.condition(7)[0]
    assert clock_controls.condition(3)[0][0][1]==-.032
