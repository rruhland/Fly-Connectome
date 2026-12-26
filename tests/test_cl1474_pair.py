"""CL1474. Verify causal accounting and two-deadline controls."""
import numpy as np
import pytest

from scripts.continual import cl1474_pair as pair


def test_archived_windows_ignore_labels_and_missing_packets():
    obs = [[False, None, np.full(5, i), np.zeros(5)] for i in range(68)]
    for i in [0, 22, 42, 45, 52]:
        obs[i][1] = [0, -1.6, 0, 0, -2., 0]
    obs[65][1] = [0, -1.8, 0, 0, +2., 0]
    games = [dict(points=[dict(obs=obs)])]
    (rows,), missing = pair.extract(games)
    assert missing == ["game0/point0/tick0"]
    assert len(rows) == 1
    np.testing.assert_allclose(rows[0][1][:, 0]*pair.TABLE_UNIT, np.arange(26, 59, 2))
    q = rows[0][1]
    original = pair.prescribe("q", q)
    changed = q.copy()
    changed[[1, 2, 4, 10, 12]] = 1.e5
    np.testing.assert_array_equal(pair.prescribe("q", changed).goal, original.goal)


def test_shuffle_preserves_marginals():
    q = np.random.default_rng(1474).normal(size=(15, 17, 5))
    a, b = pair.shape(q), pair.shape(q, True)
    np.testing.assert_allclose(a[:8,:8], b[:8,:8])
    np.testing.assert_allclose(a[8:,8:], b[8:,8:])
    assert not np.allclose(a[:8,8:], b[:8,8:])
    assert np.linalg.eigvalsh(a).min() > 0.


def test_queued_impulse_recovery_from_actions():
    rng = np.random.default_rng(1474)
    u = rng.normal(size=(1000, 5))*4.
    v = np.zeros_like(u)
    v[2:] = u[:-2]
    q = np.vstack((np.zeros(5), np.cumsum(v, 0)))
    b = pair.Response(pair.NEUTRAL)
    b.learn(pair.ALL, u, q)
    np.testing.assert_allclose(b.fit(pair.ALL).sum(1), 1.)
    np.testing.assert_allclose(b.fit(pair.ALL), np.tile(np.eye(pair.K)[2], (5, 1)), atol=.003)


def test_pending_write_contribution_to_both_deadlines():
    # Delay two. A single +3 on the previous exchange arrives two reads
    # later. Correct anticipation must cancel its entire position cost.
    g = np.eye(pair.K)[2]
    w = pair.gains(pair.SMOOTH, 6, g, [8, 16])
    no_goal = np.r_[0., 0., 0., 0., 0., 0., np.zeros(8)]
    earlier = no_goal.copy()
    earlier[0] = earlier[1] = earlier[2] = earlier[4] = earlier[6] = 3.
    # Previous command persistence remains, but is goal-independent.
    c = np.eye(16)
    independent = pair.gains(c, 6, g, [8, 16])
    assert independent @ earlier == pytest.approx(0.)
    assert w @ earlier != pytest.approx(0.)
    with pytest.raises(ValueError):
        pair.gains(c, 8, g, [8])


def test_second_effect_changes_first_action_only_when_visible():
    # Use a short visible deadline and a large opposing recovery cue.
    c = pair.SMOOTH
    g = pair.NEUTRAL
    one = pair.gains(c, 0, g, [8])
    both = pair.gains(c, 0, g, [8, 16])
    assert np.linalg.norm(both[2:4]) > 1.e-5
    assert one.shape[0] == both.shape[0]-2
    def launch(sign, serial):
        goal = np.tile(np.array([0., 0., 28.*sign, -6.*sign])[:, None], (1, 5))
        return pair.execute(pair.Task("q", goal, 1.), c, pair.Response(g),
                            1, pair.ALL, serial=serial)
    assert launch(1, True)["first"] == launch(-1, True)["first"]
    assert launch(1, False)["first"] != launch(-1, False)["first"]
