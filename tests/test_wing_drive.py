import numpy as np
from scripts.continual import wing_drive as w, wing_score as s, live_wing as live


def test_gate_and_mirror():
    f = np.array([.21,1.19,.32,-.3,-3.,1.])
    g = f*np.array([-1,1,1,-1,1,1])
    assert w.trigger(f) and w.trigger(g) and not w.trigger([.18,1.25])
    np.testing.assert_allclose(w.key(f),w.key(g))
    z = np.linspace(-1.,1.,11)
    np.testing.assert_allclose(w.reflect(w.reflect(z,f,-.75),f,-.75),z)


def test_constant_and_nearest():
    x = np.arange(60).reshape(10,6)/100.
    y = np.ones((10,11))
    np.testing.assert_allclose(w.readout(x,y,x[2]),1.)
    y[2] = 2.
    np.testing.assert_allclose(w.readout(x,y,x[2])[1],2.)
    f = np.array([.21,1.19,.32,-.3,-3.,1.])
    limits = np.tile([.086,-1.5,1.5],(5,1)).T
    bank = dict(keys=x,targets=y,center=-.74)
    action = live.stroke(f,np.zeros(5),limits,bank)
    assert action.shape==(32,5) and abs(action).max()<=.8


def test_wing_exclusions_and_credits():
    report = s.report()
    assert report==w._read(w.ROOT/'results.json')
    assert not report['advance']
    assert report['panels']['rapid']['stable']==[0,2,6,1,0]
    assert report['panels']['stand']['stable']==[0,2,1,0,0]
