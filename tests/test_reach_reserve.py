import numpy as np
from scripts.continual import reach_reserve as r,reach_reserve_score as audit


def test_interval_error_tracks_only_excess_displacement():
    bank = dict(won=np.ones(2,dtype=bool),source=np.arange(2),goal=np.zeros((2,5)),t=np.array([.5,.5]))
    m = r.Reserve(bank)
    np.testing.assert_array_equal(m.correction(np.ones(5)),0.)
    np.testing.assert_allclose(m.correction(np.full(5,-1.5)),.2)
    m.add(np.full(5,1.7),30)
    np.testing.assert_allclose(m.correction(np.zeros(5)),.4/3)


def test_reissue_games():
    assert audit.report()==audit._read(audit.ROOT/'results.json')
