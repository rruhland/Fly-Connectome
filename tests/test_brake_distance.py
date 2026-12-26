"""Prequential order, physical units, ablations and retrospective checks."""
from copy import deepcopy

import numpy as np
import pytest

from scripts.continual.brake_distance import Brake, DT, STEP, forecast
from scripts.continual.brake_distance_score import context, precision, predictions, reversal


def three(value):
    return np.full(3, float(value))


def test_pressure_lag_deceleration_and_velocity_units():
    learner = Brake()
    learner.tick(0., three(-4), three(0), three(0))
    x = learner.tick(2*DT, three(-20), three(-4), three(0))
    np.testing.assert_allclose(x['v'], -2.)
    np.testing.assert_allclose(x['d'], 0.)
    np.testing.assert_allclose(x['pressure'], 1.)
    np.testing.assert_allclose(x['gain'], 0.)
    y = learner.tick(3*DT, three(-20), three(-2), three(0))
    np.testing.assert_allclose(y['a'], (8+4)/5)
    np.testing.assert_allclose(y['gain'], 0.)
    assert np.allclose(learner.cross[:, 0]/learner.energy[:, 0], 2/17)
    assert np.allclose(learner.cross[:, 1], 0.)
    with pytest.raises(ValueError):
        learner.tick(3*DT, three(-20), three(-2), three(0))


def test_offset_skips_unobserved_intervals_and_freeze_preserves_all_statistics():
    learner = Brake()
    for i in range(3):
        x = learner.tick(i*DT, three(-5), three(-2), three(0))
        np.testing.assert_allclose(x['b'], 0.)
    x = learner.tick(3*DT, three(-5), three(-2), three(0))
    np.testing.assert_allclose(x['b'], .6)
    before = deepcopy(learner)
    for i, q in enumerate([-2, -6, -2, -1, -1], 4):
        learner.tick(i*DT, three(-5), three(q), three(0), False)
    for k in ('energy', 'cross', 'decel', 'stops', 'rest', 'quiet'):
        np.testing.assert_array_equal(getattr(learner, k), getattr(before, k))
    learner.reset()
    first = learner.tick(0., three(10), three(0), three(0))
    np.testing.assert_allclose(first['b'], .6)
    np.testing.assert_allclose(first['v'], 0.)


def test_replay_does_not_see_next_read_or_history_across_resets():
    tape = [(i*DT, three(i)*STEP, three(2*i)*STEP) for i in range(7)]
    other = tape[:4] + [(4*DT+1., three(-30)*STEP, three(-5)*STEP)] + tape[5:]
    for mode in ('live', 'reset', 'cold', 'fixed', 'counts'):
        a = list(predictions([('0', tape), ('1', tape)], 1, mode))
        b = list(predictions([('0', tape), ('1', other)], 1, mode))
        assert a[:12] == b[:12] and a[12:] != b[12:]
    for mode in ('cold', 'reset'):
        assert list(predictions([('0', other), ('1', tape)], 1, mode)) == list(
            predictions([('0', tape), ('1', tape)], 1, mode))


def test_held_event_and_retrospective_persistence():
    tape = [(i*DT, three(1)*STEP, three(v)*STEP) for i, v in enumerate([1, 1, 0, -3, -1, -3])]
    check = context(tape, 3, 0)
    assert check['held_through'] and check['held_next']
    assert check['adjacent'] == [-1, -3, 2, -2]
    assert reversal(-3, 2) and not check['survives_one_count']
    assert check['two'] == [-4, 0] and not check['two_reversal']
    assert context(tape[:-1], 3, 0)['two'] is None


def test_estimated_risk_and_grouped_ties():
    y = np.array([three(0), three(1), three(2)])
    p = forecast(y, np.ones_like(y), three(-2), {'a': three(.5)})['a']
    np.testing.assert_allclose(p[:, 0], 1.5)
    np.testing.assert_allclose(p[:, 1], 2/3)
    assert precision([1, 0, 1], [1, 1, 0]) == pytest.approx((.5 + 2/3)/2)
    assert precision([0, 0], [1, 0]) is None
