import numpy as np
import pytest

pytest.importorskip('mujoco')
from scripts.experimental import tt295_moving_capture as capture


def path(delay=0.,x=.0):
    t=np.linspace(.01,.30,141)
    points=np.stack((np.full_like(t,x), -3*(t-.2-delay), np.ones_like(t)),axis=-1)
    v=np.tile([0.,-3.,0.],(len(t),1))
    return np.c_[t,points,v]


def test_interval_captures_two_different_times_on_one_moving_face():
    n=np.array([0.,1.,0.])
    h=capture.lookup(path(), path(.014,.020), .2, 0., n,np.array([0.,-.026,1.]),.8)
    assert h[0]['dt']==pytest.approx(0.,abs=1e-8)
    assert h[1]['dt']>h[0]['dt']
    assert h[1]['radial']==pytest.approx(.02)
    assert h[0]['inward']==pytest.approx(3.8)


def test_missing_forecast_interval_is_not_interpolated():
    p=path()
    p=p[(p[:,0]<.14)|(p[:,0]>.18)]
    assert capture.flight_at(p,.16) is None
    assert capture.flight_at(p,.2) is not None


def test_non_forward_impulse_does_not_pass_analytic_departure_proxy():
    p=np.array([0.,-1.5,1.15])
    assert capture.outbound(p,[0.,-1.,2.])<0.
