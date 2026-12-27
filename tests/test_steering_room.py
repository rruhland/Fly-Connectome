import numpy as np

from scripts.continual import steering_room as steer


def test_cues_are_visible_and_new():
    mark = lambda t, v: {"t": t, "vz": v}
    obs = lambda *p: {"obs": {"samples": list(p)}}
    frames = [obs(None, mark(2, -1)), obs(mark(3, .1)), obs(mark(3, .3)), obs(mark(4, -.1))]
    assert steer.cues(frames) == [0, 1, 3]
    assert steer.cues(frames[:2]) == [0, 1, 2]
    assert steer.cues([obs(mark(2, 1), mark(3, 2))]) == [0, 0, 0]


def test_proposals_do_not_rewrite_history():
    x = np.ones((8, 35))
    branches = steer.proposals(x, [0, 2, 5])
    assert np.all(branches[0] == x)
    assert len(branches) == 937
    np.testing.assert_array_equal(branches[-1, 7, 2::11], [23]*3)
    assert np.all(branches[-1, :7] == x[:7])
    assert np.all(branches[:, :, :2] == 1)


def test_match_both_rise_and_speed_while_preserving_expiry():
    h = np.zeros((4, 4, 5))
    h[:, 1:3] = [[.1, .06, -.14, .4, 0], [.12, .055, -.33, .64, 0]]
    h[1, 1, 1] -= .004
    h[2, 1, 0] -= .011
    h[3, 2, 3] = .7
    hits, high, match, vy, _ = steer.measures(h, .7)
    np.testing.assert_array_equal(hits, [2, 2, 2, 1])
    np.testing.assert_array_equal(hits, high)
    np.testing.assert_array_equal(match, [True, False, False, True])
    assert np.all(vy == -.14)
