import numpy as np
from scripts.continual import visible_returns as actor,visible_returns_score as score


def test_no_clock_restarts_without_observations():
    track = actor.Flight()
    for i in range(3):
        p = np.array([.01,0.,1.4-4.905*(i/60)**2,0.,0.,-9.81*i/60])
        est = track.update(i,p,1.2)
    np.testing.assert_allclose(est[0],60*np.sqrt(.2/4.905))
    assert track.update(3,None,1.2) is None
    assert track.update(4,np.array([0.,0.,1.21,0.,0.,2.]),1.2) is None


def test_reissue_both_views():
    assert score.report()==score._read(score.ROOT/'results.json')
