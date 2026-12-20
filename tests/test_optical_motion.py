import numpy as np
import pytest
from scripts.continual import optical_motion as model,optical_exchange as live


def test_robust_prediction():
    x = np.random.default_rng(10).normal(size=(100,3))
    y = 2*x+[.1,-.5,.4]
    y[0] = 200
    np.testing.assert_allclose(model.robust(x,y),[2,.1,-.5,.4],atol=1.e-6)


def test_crossing_and_reversal():
    pred = np.array([[0,0,.8],[0,0,1.],[1,0,.5]])
    dt,xy,v = model.crossing(pred,.9)
    assert dt==pytest.approx(.04)
    np.testing.assert_allclose(xy,[.2,0.])
    np.testing.assert_allclose(v,[30,0,-15])
    assert model.crossing(pred,.1) is None
    with pytest.raises(ValueError):
        model.path(pred[:2],None)


def test_gap_and_missing_data():
    a = np.column_stack((np.arange(8)/30,np.ones((8,3))))
    a[3,1] = np.nan
    assert model.windows(a,3,1).shape==(1,4,3)
    a[6:,0] -= .2
    assert len(model.windows(a,3,1))==0


def test_only_consecutive_packets():
    m = live.Incoming(None)
    x = lambda z,v=-1.:np.array([0.,0.,z,0.,0.,v])
    assert m.update(2,x(2.),0.) is None
    assert m.update(4,x(1.8),0.) is None
    assert m.update(8,x(1.4),0.) is None
    assert m.update(10,x(1.2),0.) is None
    assert m.update(12,x(1.),0.)[0]==pytest.approx(22)
    assert m.update(14,x(1.1,1.),0.) is None
