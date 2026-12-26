"""Tests for the five-read reversal forecast and delayed observations."""
import numpy as np
import pytest

from scripts.continual.turn_lead import History, STEP, alerts, grade, predict
from scripts.continual.turn_lead_score import replay, stream


def tape(values):
    return [(i*33., np.full(3, STEP), np.full(3, x*STEP)) for i, x in enumerate(values)]


def test_completion_and_no_cross_activation_shortcut():
    path = tape([0, -3, -4, -2, 0, -3])
    for direct in (False, True):
        h = History(center=direct)
        h.start()
        for row in path[:4]:
            h.tick(*row)
            assert not h.completed
        f = h.tick(*path[4])
        assert len(h.completed) == 1
        finished = h.completed[0]
        assert f.read == 4
        v = finished.frame.known
        np.testing.assert_allclose(v+finished.future[:, 0], -4)
        np.testing.assert_allclose(finished.future[:, 1], 4)
        h.start()
        for row in path[:4]:
            h.tick(*row)
        assert len(h.completed) == 1


def test_order_and_exact_match():
    path = tape([0, -3, -4, -2, 0, 2, 4])
    rows, missing = replay([('a', path), ('b', path)], 1)
    assert len(missing) == 9 and len(rows) == 9
    first = rows[0]
    assert first['event'] and first['unchanged'] and first['i'] == 2
    assert first['observed'] == [-4, 4]
    assert first['scores']['carry']['energy'] == pytest.approx(0.)
    assert first['scores']['direct']['energy'] == pytest.approx(0.)
    assert first['scores']['fixed'] == first['scores']['carry']
    assert first['scores']['cold'] == first['scores']['still']
    assert first['scores']['reset'] == first['scores']['still']
    assert first['scores']['reverse']['risk'] == 0.
    # At the first decision, change the center itself, later commands, and time.
    other = path[:2] + [(77., np.full(3, -20*STEP), np.full(3, 10*STEP))] + path[3:]
    before = next(stream([('a', path), ('b', path)], 1))
    after = next(stream([('a', path), ('b', other)], 1))
    assert before[0] == after[0]
    for name, (draws, w, donors) in before[1].items():
        alternative, weights, source = after[1][name]
        np.testing.assert_array_equal(draws, alternative)
        np.testing.assert_array_equal(w, weights)
        assert donors == source


def test_single_donor_per_movement_and_signed_associations():
    h = History()
    for _ in range(5):
        h.start()
        for row in tape([0, 2, 4, 1, -2, 3, 6, 5, 9]):
            f = h.tick(*row)
    y, w, donors = predict(f, h.completed, 0)
    assert len(set(x[0] for x in donors)) == 3
    assert w.sum() == pytest.approx(1.)
    rev, w2, donors2 = predict(f, h.completed, 0, kind='reverse')
    assert donors == donors2
    np.testing.assert_array_equal(w, w2)
    np.testing.assert_allclose(y+rev, np.tile([8., 0.], (3, 1)))
    with pytest.raises(ValueError):
        h.tick(0., np.zeros(3), np.zeros(3))


def test_joint_energy_score_and_rounded_turns():
    x = np.array([[4., -3.], [4., 1.]])
    r = grade(x, np.array([.5, .5]), x[0])
    assert r == dict(energy=1., risk=.5, estimate=[4., -1.])
    np.testing.assert_array_equal(alerts(np.array([[3., -3.], [2., -4.], [3., 4.]])),
                                  [True, False, False])


def test_mask_removes_only_current_selection():
    from scripts.continual.turn_lead_timing import hold

    h = History(center=True)
    for last in (-5, 1):
        h.start()
        for i, (stamp, u, q) in enumerate(tape([0, 2, 4])):
            frame = h.tick(stamp, u*last if i == 2 else u, q)
        if last < 0:
            masked = hold(frame)
            assert not np.array_equal(masked.x, frame.x)
        else:
            np.testing.assert_array_equal(masked.x, frame.x)
            np.testing.assert_array_equal(masked.scale, frame.scale)
            np.testing.assert_array_equal(masked.known, frame.known)
