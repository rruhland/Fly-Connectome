import numpy as np

from scripts.experimental import tt717_paid_replay as R


def test_replay_credits_a_lost_stroke_once():
    z = np.zeros((3, 2, 3))
    z[:, :, 1] = 1.
    z[2, 1, 1] = 0.
    score = R.utility(z, np.ones(2))
    assert score[0]-score[1] == 1.


def test_same_total_can_hide_replacement():
    z = R.retention(np.array([1, 0, 1]), np.array([0, 1, 1]))
    assert z == dict(kept=1, lost=1, added=1)
