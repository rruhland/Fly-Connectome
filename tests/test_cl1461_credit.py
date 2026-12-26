import numpy as np

from scripts.continual.cl1461_credit import credit, plane


def test_passive_opening_and_lost_streak():
    p = dict(lift=.051,rise=.045,radius=.076)
    v = dict(p,lift=.05)
    result = credit([v,p,v,p])
    assert result == dict(touch=True,rise=3,power=1,disk=1,active=2)
    assert credit([p,dict(p,radius=.077)])['disk']==0


def test_velocity_at_contact():
    n = np.array([0.,0.,1.])
    p = np.array([0.,.03,.025])
    lift,radius = plane(p,n,n*.001,n,n*0,.01)
    np.testing.assert_allclose([lift,radius],[.1,.03])
