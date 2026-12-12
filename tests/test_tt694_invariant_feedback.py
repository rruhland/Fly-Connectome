import numpy as np
from scripts.experimental import tt694_invariant_feedback as T


def test_changing_feedback_preserves_demonstrated_rates():
    rng = np.random.default_rng(694)
    base = rng.normal(size=(5,15))
    ks = T.gains(base,np.vstack([np.zeros(6),rng.normal(size=(4,6))]))
    np.testing.assert_array_equal(base,ks[0])
    s = rng.normal(size=(10,15))
    u = rng.uniform(-.8,.8,(10,5))
    d = T.encode(u,s,ks)
    for drive,k in zip(d,ks,strict=True):
        np.testing.assert_allclose(drive-s@k.T,u,atol=1.e-12)


def test_equal_rewards_leave_gains_unchanged():
    x = np.linspace(-.6,.6,6)
    np.testing.assert_array_equal(T.improve(x,np.ones((4,6)),np.zeros(4)),x)
    assert T.reward(np.array([1.,1.,1.]))>T.reward(np.array([1.,1.,.3]))>T.reward(np.array([1.,0.,0.]))
