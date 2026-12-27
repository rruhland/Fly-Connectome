"""CL1905. Spatial windows, bounded deferrals, prior wins and paired physical replies."""
import json

import numpy as np
import pytest

from scripts.continual import interior_contact as fit, interior_contact_deadline as clock
from scripts.continual import interior_contact_score as score, interior_contact_chart as chart


def test_bands_and_clock():
    path = np.column_stack((np.linspace(.05, .65, 200), np.zeros(200), np.linspace(-1., -1.8, 200)))
    x = fit.targets(path)
    assert len(x) == 32 and x[:, 0].min() > 7./60.
    assert min(x[:16, 2]) > max(x[16:, 2])
    with pytest.raises(ValueError):
        fit.targets(path[:4])


def test_lowest_cost_distinct_times():
    assert fit.separated([2., 0., 1., 3.], [20., 19.2, 19.3, 22.]) == [1, 3]


def test_landing_and_interior_both_required():
    g = dict(win=True, radius=.050)
    assert fit.stable(dict(grades=[g]*3))
    assert not fit.stable(dict(grades=[g]*2))
    for bad in (dict(g, win=False), dict(g, radius=.051), dict(g, radius=None)):
        assert not fit.stable(dict(grades=[g, g, bad]))


def test_wait_and_recover():
    goal = np.full((35, 5), .2)
    old = np.zeros_like(goal)
    limits = np.array([[.07]*5, [-1.]*5, [1.]*5])
    x = clock.wait(old, goal, np.zeros(5), limits, np.array([7, 0, 0, 0, 0]))
    assert not x[:7, 0].any() and x[7, 0] == .8
    np.testing.assert_array_equal(x[:, 1:], goal[:, 1:])
    np.testing.assert_allclose(x.sum(0), goal.sum(0))


def test_archive_results_and_matched_prefixes():
    result = json.loads(score.RESULT.read_text())
    assert all(score.digest(k) == h for k, h in result['pins'].items())
    assert all(r['exact_prefix'] and r['award'] != r['alternate'] for r in result['actual'])
    assert result['groups']['early_front']['saves'] == [2, 4, 8]
    assert result['groups']['early_front']['losses'] == 16


def test_timing_and_pan():
    rows = chart.read(chart.pan.OUT)['rows']
    assert len(rows) == 3
    assert all(chart.pan.digest(k) == h for k, h in chart.read(chart.pan.OUT)['pins'].items())
    for r, (i, last, paid, different, inward) in zip(rows, chart.timeline(), strict=True):
        assert r['i'] == i and last < paid < different <= inward
        assert fit.stable(r['dense'][-1]) and not any(map(fit.stable, r['dense'][:-1]))
        assert not fit.stable(r['pan'][-1])
