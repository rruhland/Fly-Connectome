import numpy as np
from scripts.experimental import tt672_whole_policy as T


def test_reward_prefers_legal_then_central_and_lesser_fault():
    y = np.array([[-4.,1.,1.2],[-4.,1.,.4],[3.,1.,0.],[6.,0.,0.],[12.,0.,0.]])
    assert np.all(np.diff(T.reward(y))<0)


def test_equal_opposite_results_cancel_and_swapping_winner_flips_update():
    rng = np.random.default_rng(672)
    x = rng.normal(size=(12,3,12))
    changes = np.stack([T.noise(np.eye(100),0,i) for i in range(len(x))])
    y = np.zeros((len(x),1+2*T.PAIRS,3))
    assert not np.any(T.update(x,changes,y))
    y[:,1,1] = 1.
    theta = T.update(x,changes,y)
    assert np.linalg.norm(theta)>0
    y[:,[1,1+T.PAIRS]] = y[:,[1+T.PAIRS,1]]
    np.testing.assert_allclose(T.update(x,changes,y),-theta)


def test_phase_readout_has_no_access_to_other_clock_features():
    x = np.zeros((12,3,12))
    x[:,1] = 1.
    changes = np.ones((12,T.PAIRS,20,5))
    y = np.zeros((len(x),1+2*T.PAIRS,3))
    y[:,1,1] = 1.
    theta = T.update(x,changes,y)
    assert not np.any(theta[:,:5]) and not np.any(theta[:,10:])
    assert np.all(theta[:,5:10]>0)
