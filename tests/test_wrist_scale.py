import numpy as np
from scripts.continual import wrist_scale as link,wrist_scale_score as score


def test_consistent_position_and_bounded_actuation():
    x = np.linspace(-1.,1.,6)
    limits = np.tile([[.09],[-1.5],[1.5]],(1,5))
    u = np.full((32,5),.8)
    for gain in link.GAINS:
        np.testing.assert_allclose(link.convert(link.convert(x,gain),1/gain),x)
        t = link.sense(dict(q=x,ref=x,x=x),gain)
        v = link.actuate(u,t['ref'][4],limits,gain)
        assert np.max(abs(v))<=.8
        np.testing.assert_array_equal(v[:,:4],u[:,:4])
        np.testing.assert_allclose(v[0,4],min(gain*.8,.8))
        if gain==1.:
            np.testing.assert_array_equal(v,u)


def test_pilot_excludes_single_sided_solutions_from_conflicts():
    y = np.zeros((3,3,5),bool)
    y[:,1,0] = True
    y[0,2,0] = y[1,2,1] = True
    assert score.score(y,np.arange(3))['conflict']==[1]
    assert score.report()['advance']
