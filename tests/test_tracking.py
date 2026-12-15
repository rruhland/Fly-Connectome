import numpy as np
from scripts.continual import tracking as t, tracking_score as score


def test_mirrored_updates_and_sign_masks():
    state = np.zeros((7,5))
    error = np.full_like(state,.2)
    error[2,0] = np.nan
    t.update(state,[-.5],error,np.array([1,0,0,1,0,0,0]),False)
    np.testing.assert_array_equal(state[0],[-.04,.04,.04,.04,-.04])
    np.testing.assert_array_equal(state[4],state[0])
    np.testing.assert_array_equal(state[[1,2,3,5,6]],0)


def test_bounded_ramp():
    lim = np.broadcast_to(np.array([.08,-1.,1.])[:,None],(3,5))
    u = t.motion(np.zeros(5),lim,np.ones(5),18,np.full(5,.06),np.ones((2,5))*.08)
    assert np.abs(u).max()<=.8
    assert np.abs(.08*u.cumsum(1)).max()<=1.+1.e-12


def test_online_choices_reconstructed():
    assert score.report()==t.read(t.ROOT/'results.json')
