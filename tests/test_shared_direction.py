import numpy as np
from scripts.continual import shared_direction as motor,shared_direction_score as score


def test_trials_share_radius_and_axes():
    x = motor.directions(0,0)
    np.testing.assert_array_equal(x,motor.directions(3,18))
    np.testing.assert_allclose(x@x.T,motor.prior.D*np.eye(motor.N),atol=1.e-12)


def test_permutation_requires_positive_agreement_and_rejects_ties():
    x = np.arange(-4.,4.)
    assert score.contrast([x,x])['passed']
    assert not score.contrast([x,-x])['passed']
    assert score.contrast([x,x*0])['p']==1.


def test_longer_game_cannot_dominate_panel():
    rows = [dict(panel=p,id=i,leg=0,difference=[float(i==0)]*8)
            for p in (0,1) for i in range(16)]
    rows.extend(dict(panel=0,id=0,leg=k,difference=[1.]*8) for k in range(1,8))
    d = score.analyze(rows,'all')
    np.testing.assert_allclose(d['panel'],1/16)
