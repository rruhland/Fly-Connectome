import json

import numpy as np
import pytest

from scripts.continual import drive_margin as m, drive_margin_score as score


def test_direction_gains_signed_speed_without_moving_normal():
    j = np.zeros((6, 5))
    j[1] = [.3, .1, -.2, .05, 0.]
    j[3] = [1., 0., 0., 1., 0.]
    j[5] = [0., 1., 1., 0., 0.]
    n = np.array([0., 1., 0.])
    s = np.array([.04, .06, .04, .06, .06])
    u = m.direction(j, n, np.array([.02, -.01, .04]), s)
    np.testing.assert_allclose(j[3:]@(u*s), 0., atol=1e-12)
    assert (j[:3]@(u*s)@n)*60 == pytest.approx(m.REQUEST)
    np.testing.assert_array_equal(m.direction(np.zeros_like(j), n, np.zeros(3), s), np.zeros(5))


def test_filter_constraints_hold_at_fractional_times_before_clipping():
    h = np.array([[1., 0., 0.], [.2, .5, .3]])
    for at in (23., 29.37, 37.):
        p = m.pulse(h, at, 46)
        assert not np.any(p[:8])
        np.testing.assert_allclose(p.sum(0), 0., atol=1e-12)
        for rate, kernel in zip(p.T, h):
            measured = np.convolve(rate, kernel)[:len(rate)]
            pos = measured@np.clip(at-np.arange(len(rate)), 0., 1.)
            assert pos == pytest.approx(0., abs=1e-12)
            assert measured[int(at)] > 0


def test_close_requires_drive_loft_and_forward():
    case = dict(drive=.01, loft=.49, forward=.05)
    assert score.close(case)
    for alt in (dict(loft=-.5), dict(drive=0.), dict(forward=.049)):
        assert not score.close(case | alt)


def test_unreadable_or_repeated_cases_cannot_pass_alone():
    item = {"public":{"packet":.1, "proxy":-.1}, "8":{"forward":.1}, "16":{"forward":.06}}
    group = [dict(item, id=0) for _ in range(4)]
    assert not score.signs(group)["packet"]["passes"]
    for i, r in enumerate(group):
        r["id"] = i
    group[-1]["public"] = None
    assert score.signs(group)["packet"]["passes"]
    assert not score.signs(group)["proxy"]["passes"]
    group[-2]["public"] = None
    assert not score.signs(group)["packet"]["passes"]


def test_locked_panel():
    stats = score.read()
    assert len(stats["records"]) == 24
    assert stats["weaker"]["n"] == stats["stock"]["n"] == 6
    rows = json.loads((m.ROOT/"results.json").read_text())["rows"]
    assert all(r["first"] >= 8 for r in rows)
    assert all(e["peak"] <= .15+1e-12 for r in rows for e in r["edits"])
    with pytest.raises(AssertionError):
        score.summarize(rows[:-1]+rows[:1])
