import numpy as np
from scripts.continual import expanded_effects as library,expanded_games as live


def test_exclude_short_history_and_preserve_measured_lag():
    q = np.zeros((4,5))
    u = np.ones_like(q)*.4
    limits = np.array([[.1]*5,[-.07]*5,[.07]*5])
    row = dict(steps=[3,4],key=[0,0,3/60],q=[q,q],u=[u,u])
    assert library.effects(row,0,np.zeros(5),limits) is None
    y = library.effects(row,1,np.zeros(5),limits)
    np.testing.assert_allclose(y[:5,0,0],[0,.4,.7,.7,.7])
    np.testing.assert_allclose(y[:4,1],-y[:4,0])
    np.testing.assert_array_equal(y[4:,1:],0.)
    np.testing.assert_allclose(y[1:4,3],.4)


def test_expanded_live_bank_uses_the_single_model_online_path():
    assert live.Expanded.actors is library.prior.Learned.actors
    assert live.Expanded.actors is not library.Readout.actors
