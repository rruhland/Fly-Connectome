"""CL2025. Measured rate acquisition, posture and archive checks."""
import json

import numpy as np
import pytest

from scripts.continual import rival_crossing as motor, rival_crossing_score as score


def test_rates_do_not_cross_point_boundaries():
    points = [dict(obs=[[None, None, [start+sign*i]*5] for i in range(9)])
              for start, sign in ((0, -2), (1000, 1))]
    rates = motor.speed([dict(points=points)])
    np.testing.assert_allclose(rates[0], -1.97)
    np.testing.assert_allclose(rates[1], .97)


def test_guard_prior_intervals_in_conflict():
    first = np.array([[-1., 2., 0.], [1., 3., 1.]])
    second = np.array([[-.5, -1., 4.], [1., 0., 3.]])
    np.testing.assert_array_equal(motor.shared(first, second), [.25, 2., 1.])
    with pytest.raises(ValueError):
        motor.shared(first[::-1], second)


def test_absolute_goal_is_kept_from_new_stance():
    bank = (np.zeros((32, 6)), np.zeros((32, 11)))
    read = motor.Direct(bank, [0.]*5)
    start = np.full(5, .1)
    limits = np.array([[.08]*5, [-1.]*5, [1.]*5])
    tape, _ = read.decode(np.array([0., 1., .5, 0., -3., 0.]), start, limits, "travel")
    np.testing.assert_allclose(start+tape.sum(0)*limits[0], 0., atol=1.e-10)
    with pytest.raises(ValueError):
        read.decode(np.zeros(6), start, limits, "unknown")


def test_reissue_all_archived_totals_and_hashes():
    report = json.loads(json.dumps(score.analyze()))
    saved = json.loads(score.OUT.read_bytes())
    assert saved.pop("cpu") > 0 and report.pop("cpu") > 0
    assert report == saved
    assert not report["passes"]
    for panel, n, active in [("development", 181, 11), ("transfer", 139, 8)]:
        result = report[panel]
        assert result["n"] == n and result["active"] == active
        assert result["high"]["direct"] == result["high"]["shared"]
    earlier = report["development"]["totals"]
    assert len(earlier["fast"]["displaced"]) == 4
    assert len(earlier["direct"]["displaced"]) == 2
    assert earlier["direct"]["stable_gains"] == 6
