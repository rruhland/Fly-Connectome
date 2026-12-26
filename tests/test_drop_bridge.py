import json
import numpy as np
import pytest

from scripts.continual import drop_bridge as run, drop_bridge_score as score


def test_three_endpoints_hold_and_reversal():
    d = [dict(changes=[[-4, 5, 7], [0]*3, [0]*3])]
    a, b = (np.array(run.commands(d, mode))/run.STEP for mode in (False, True))
    assert a.shape == b.shape == (14, 5)
    np.testing.assert_array_equal(a[0], [0, -4, 5, 7, 0])
    for x in (a, b):
        assert not x[5:].any()
        np.testing.assert_array_equal(abs(np.diff(x, axis=0, prepend=0)).sum(0), [0, 8, 10, 14, 0])
    assert abs(np.diff(b, axis=0, prepend=0)).max() == 3


def test_first_transition_has_no_future_information():
    v = np.array([[2., 3., 4.], [2., 4., 5.], [9., 1., 5.]])
    x = score.design(v).reshape(2, 3, 3, 8)
    np.testing.assert_array_equal(x[0, :, :, 0], np.diag(v[0]))
    assert not x[0, :, :, 1:].any()
    np.testing.assert_array_equal(x[1, :, :, 1], np.diag(v[0]))
    np.testing.assert_array_equal(x[1, :, :, 0], np.diag(v[1]-v[0]))
    v[-1] *= -1
    np.testing.assert_array_equal(x.ravel(), score.design(v).ravel())


def test_one_pass_matches_independent_batch():
    from scripts.continual import arm_profile
    profile = arm_profile.Profile()
    prior = profile.save()
    rng = np.random.default_rng(1483)
    u = rng.uniform(-1., 1., (15, 5))
    q = np.vstack((np.zeros(3), rng.uniform(-.5, .5, (14, 3))))
    estimated = run.fit(profile, u, q)
    np.testing.assert_allclose(estimated, score.dense(u[:, 1:4], q, prior), atol=1e-10)


def test_consecutive_power_requires_both_criteria():
    strong = dict(speed=.0501, rise=.045)
    weak = dict(speed=.05, rise=.046)
    low = dict(speed=.17, rise=.04499)
    for fail in (weak, low):
        assert score.powered([fail, strong, fail, strong]) == 1
    assert score.powered([]) == 0


def test_omission_and_displacement():
    assert not score.compare([2, 1], [0, 1])["passed"]
    c = score.compare([2, 2, 0], [0, 0, 1])
    assert c["omit"] == 1 and c["losses"] == [2] and not c["passed"]
    assert score.compare([2, 2], [0, 0])["passed"]


def test_divergence_includes_observation_at_first_changed_write():
    a, b = score.trajectories(0)["table"], run.original(0)
    change = score.divergence(a, b)
    assert change is not None
    a["trace"][change["index"]]["obs"] = None
    with pytest.raises(AssertionError):
        score.divergence(a, b)


def test_protocol_pin():
    assert run.digest(run.ROOT/"PROTOCOL.md") == run.LOCK
    data = json.loads((run.ROOT/"calibration.json").read_text())
    assert len(data["samples"]) == 6 and len(data["setups"]) == 4


def test_recovery_excludes_approach_and_keeps_both_phases():
    unit = np.radians(run.STEP)
    def game(axis):
        p = np.zeros((13, 5))
        p[0, 1:4] = -6
        p[4, axis+1] = -14  # Too large, choose next phase instead.
        p[5, axis+1] = -4
        obs = [[None, None, None, list(r*unit)] for r in p]
        return dict(points=[dict(obs=obs)], requests=[dict(tick=0, recovery=4)])
    result = list(run.endings(game(j) for j in (0, 1, 2, 2, 1, 0)))
    assert [v["tick"] for v in result] == [5]*6
    assert result[1]["changes"] == [[0, 4, 0], [0, 0, 0], [0, 0, 0]]
