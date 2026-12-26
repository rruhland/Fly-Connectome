import json

import numpy as np
import pytest

from scripts.continual import filtered_drive as m, filtered_drive_score as score


def test_read_precedes_write_and_lag_includes_the_preceding_increment():
    q = np.ones(5)
    history = np.repeat([[-.1], [0.]], 5, axis=1)
    limits = np.outer([.2, -1., 1.], np.ones(5))
    filters = np.tile([.75, .25], (5, 1))
    rate = np.outer([.5, -.5, 0.], np.ones(5))
    path = m.response(q, history, limits, filters, rate)
    np.testing.assert_allclose(path, np.outer([1., 1.1, 1.05, 1.025], np.ones(5)))


def test_reference_stop_matters_even_for_small_commands():
    q = np.ones(5)
    limits = np.outer([.1, -1., 1.], np.ones(5))
    rate = np.outer([.1, -.1], np.ones(5))
    path = m.response(q, q[None], limits, np.ones((5, 1)), rate)
    np.testing.assert_allclose(path, np.outer([1., 1., .99], np.ones(5)))


def test_position_protection_removes_a_false_second_direction():
    jac = np.zeros((5, 6, 5))
    jac[:, 0, 0] = 3.
    jac[:, 1, 1] = 2.
    jac[:, 3, 1] = 1.
    null, result = m.protect(jac)
    np.testing.assert_allclose(jac[2, 3:]@null, 0., atol=1e-12)
    assert result["rank"] == 1
    jac[:, 1, 2] = .2
    assert m.protect(jac)[1]["rank"] == 2


def test_symmetric_rate_scale_and_window_sides():
    rate = np.array([[.7, 0.]])
    scale, change = m.balanced(rate, np.array([[.2, .1]]))
    assert scale == pytest.approx(.5)
    assert np.max(abs(rate+change)) <= .8
    assert np.max(abs(rate-change)) <= .8
    sample = np.zeros((5, 7))
    sample[:, 0] = -.1
    assert m.passes(sample, "speed", -1)
    sample[4, 1] = .51
    assert not m.passes(sample, "speed", -1)


def test_archived_intervention_falsifies_direction_after_anchoring():
    audit = score.read()
    assert audit["predicted_drive_up_all_offsets"] == audit["public_drive_down"] == 12
    assert audit["anchored_drive_up"] == 12
    assert audit["expanded"]["rank_two"] == 12 and audit["pulse"]["rank_two"] == 0
    assert audit["speed"]["passes"] == 8 and not audit["plausible"]
    rows = json.loads((m.ROOT/"results.json").read_text())["rows"]
    for r in rows:
        hit = r["diagnostics"]["angle1"]
        observed = r["projection"]["angle"]["arms"]["1"]
        assert hit["free"][2][1] > 0
        assert (observed["effect"][2][1] < 0) == (hit["axes"] == [2])
    with pytest.raises(ValueError):
        score.summary(rows[:-1])
