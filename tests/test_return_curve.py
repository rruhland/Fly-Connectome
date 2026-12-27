"""CL1655. Decoder algebra, bounded recovery, archived active trial contrasts."""
import json

import numpy as np
import pytest

from scripts.continual import return_curve as curve, return_curve_score as score

LIMITS = np.array([[.1]*5, [-1.]*5, [1.]*5])


def test_transform_honors_displacement_and_stationarity():
    rng = np.random.default_rng(1655)
    for t in (3, 26, 45):
        old = rng.uniform(-.1, .1, (t+1, 5))
        readout = curve.readout(t)
        assert not readout.flags.writeable
        u = readout @ old
        assert len(u) == t+27
        for mark in (t-2, t+1):
            np.testing.assert_allclose(u[:mark].sum(0), old[:mark].sum(0), atol=1.e-12)
        np.testing.assert_allclose(u.sum(0), 0., atol=1.e-12)
        # At an optimum, any local redistribution preserving the three sums
        # has zero first-order effect on the quadratic objective.
        gradient = u.copy()
        gradient[:t+1] -= old
        gradient[t+1:] *= .1
        gradient += 8*np.diff(np.pad(u, ((2,2),(0,0))), 4, axis=0)
        for part in np.split(gradient, [t-2, t+1]):
            np.testing.assert_allclose(np.diff(part, axis=0), 0., atol=1.e-12)
    with pytest.raises(ValueError):
        curve.readout(2)


def test_same_tail_and_no_future_dependence():
    u = np.random.default_rng(13).normal(0., .08, (46,5))
    pair, reason = curve.movements(u, 26, np.zeros(5), LIMITS)
    assert reason is None
    np.testing.assert_array_equal(pair['detached'][:27], u[:27])
    np.testing.assert_array_equal(pair['coupled'][27:], pair['detached'][27:])
    assert not np.array_equal(pair['coupled'][:27], u[:27])
    u[27:] += 2
    other, _ = curve.movements(u, 26, np.zeros(5), LIMITS)
    for k in pair:
        np.testing.assert_array_equal(pair[k], other[k])


def test_limit_projection_preserves_stroke_constraints_and_rest():
    u = np.zeros((46,5))
    u[20:27,2] = .1
    ref = np.array([0., 0., -1., 0., 0.])
    pair, reason = curve.movements(u, 26, ref, LIMITS)
    assert reason is None and pair['excursion'][2] > 1.e-4
    for mode in curve.MODES:
        path = ref+LIMITS[0]*pair[mode].cumsum(0)
        assert np.max(abs(path)) <= 1.+1.e-12
        for mark in (24, 27):
            np.testing.assert_allclose(path[mark-1], ref+LIMITS[0]*u[:mark].sum(0), atol=1.e-12)
        np.testing.assert_allclose(path[-1], ref, atol=1.e-12)
    assert curve.movements(-u, 26, ref, LIMITS)[1] == 'displacement'


def test_infeasible_rate_or_clock_protects_original():
    u = np.zeros((46,5))
    u[20,1] = .81
    assert curve.movements(u, 26, np.zeros(5), LIMITS) == (None,'command')
    assert curve.movements(u, 46, np.zeros(5), LIMITS) == (None,'clock')


def test_rapid_turns_count_within_axis_and_threshold_only():
    u = np.array([[1,-1,1,-1], [1,-1,0,1], [1,-.0001,1,-1]]).T
    assert score.rapid(u) == [2,0,0]


def test_rebuild_all_scores_from_public_tapes_and_native_events():
    result = score.report()
    assert result == json.loads((curve.ROOT/'results.json').read_text())
    assert len(result['rows']) == result['completed']//2
    orig, joint, tail = (result['total'][k] for k in score.ROLES)
    for s in (joint, tail):
        assert s['legal']-orig['legal'] == s['vs_original']['gained']-s['vs_original']['lost']
        assert s['legal'] <= s['hit'] <= s['delivered'] <= s['first'] <= s['first_hit']
