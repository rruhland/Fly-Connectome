import json

import numpy as np
import pytest

from scripts.continual import signed_response as model, signed_response_archive as archive
from scripts.continual import signed_response_score as score


def test_commands_are_applied_after_read_and_encoder_feedback_is_lagged():
    u = np.zeros((2, 10, 5))
    u[0, 0, 2] = 1.
    q = np.zeros_like(u)
    q[0, 0, 4] = 3.
    x = model.design(u, q)
    assert x[0, 0, 0, 2, 0] == 1.
    assert x[0, 0, 1, 4, 0] == 0.
    assert x[0, 1, 1, 4, 0] == 3.
    assert x[0, 7, 0, 2, 7] == 1.
    assert not x[0, 8, 0].any()
    assert not x[1].any()
    w = np.zeros((2, 5, model.LAGS, 5))
    w[0, 2, 0, 4] = 3.
    w[1, 4, 0, 4] = .5
    pred = model.rollout(u, w)
    np.testing.assert_allclose(pred[0, :, 4], 3.*.5**np.arange(10))
    assert not pred[1].any()
    xy = model.design(u, pred).reshape(2, 10, -1)
    np.testing.assert_allclose(xy@w.reshape(-1, 5), pred)


def test_difference_follows_rate_and_position_limits():
    rates = np.zeros((3, 2, 5))
    rates[1, :, 1] = [1., -.1]
    rates[2, :, 1] = [-1., .1]
    limits = np.ones((3, 5))
    limits[1] *= -1
    q = model.references(np.full(5, .9), rates, limits)
    np.testing.assert_allclose(q[:, :, 1], [[.9, .9, .9], [.9, 1., .9], [.9, .1, .2]])
    effects = model.contrasts(np.diff(q, axis=1))
    np.testing.assert_allclose(effects[:, 0, 1], [.1, -.8, .45, -.35])


def test_duplicate_is_equivalent_to_own_axis_ridge():
    rng = np.random.default_rng(1526)
    x = rng.normal(size=(67, 2, 5, model.LAGS))
    y = rng.normal(size=(67, 5))
    fitted = model.fit(x, y, coupled=False)
    for i in range(5):
        a = x[:, :, i].reshape(len(x), -1)
        w = np.linalg.solve(a.T@a+model.RIDGE*np.eye(a.shape[1]), a.T@y[:, i])
        np.testing.assert_allclose(fitted[:, i, :, i].ravel(), w)
        assert not fitted[:, i, :, (i+1) % 5].any()


def test_prefix_and_timing():
    w = np.ones((2, 5, model.LAGS, 5))*.03
    prefix = np.ones((5, 5))
    u = np.zeros((3, 10, 5))
    u[2, 6, 0] = 1.
    output = model.predict(prefix, u, w*0., dict(test=w))['test']
    np.testing.assert_array_equal(output[:, :7], 1.)
    assert (output[2, 7] > 1.).all()
    with pytest.raises(ValueError):
        model.predict(np.ones((6, 5)), u, w*0., dict(test=w))
    u[2, 3, 0] = .1
    with pytest.raises(ValueError):
        model.predict(prefix, u, w*0., dict(test=w))


def test_no_future_read_in_forecast_or_padding_in_score():
    # Alter every future public label, holding command tapes and the prefix fixed.
    w = np.zeros((2, 5, model.LAGS, 5))
    w[0, 0, 0, 1] = 1.
    q = np.zeros((3, 12, 5))
    u = q.copy()
    u[1, 4, 0] = .2
    case = archive.TestCue(12, 0, np.zeros(5), u, q[0, :5], np.array([0., 1., .2, 0., 0., 0.]),
                           dict(stock=q, medium=q.copy()), dict(stock=[12]*3, medium=[12]*3))
    limits = np.ones((3, 5))
    limits[1] *= -1.

    def pose(x):
        return np.c_[x[:, :3], np.zeros(len(x)), np.ones(len(x)), np.zeros(len(x))]

    def run():
        return score.evaluate([case], limits, w, dict(full=w), pose, np.zeros(3))[0]

    first, = run()
    q[1, 5:, 1] = np.arange(7)
    second, = run()
    assert first['forecasts'] == second['forecasts']
    assert first['actual'] != second['actual']
    case.steps['stock'][1] = 11
    assert not run()


def test_normal_rotation_contributes_point_speed():
    def pose(x):
        theta = x[:, 0]
        return np.c_[np.zeros((len(x), 4)), np.cos(theta), np.sin(theta)]
    q = np.zeros((1, 2, 5))
    q[0, 0, 0] = -.02
    f = np.array([0., -1., 1./60., 0., 0., 0.])
    values = model.measure(q, np.array([1]), f, pose, np.array([0., -1.53, 0.]))
    np.testing.assert_allclose(values[0, 0, 0], 60*np.sin(.02))


def test_detect_repeated_physical_launch_despite_distinct_ids():
    def game(i):
        shot = {p+a: 0 for p in ('pos_', 'vel_', 'w_vel_') for a in 'xyz'}
        return dict(points=[dict(card=dict(id=i, seed=i, reply_seed=i), shot=dict(shot, id=i))],
                    complete=True, requests=[dict(choice=dict(f=[i]))])
    with pytest.raises(ValueError, match='Launch repeated'):
        archive.check_launches([game(12), game(13)])


def test_launch_weighting_and_absent_sign():
    games = np.array([12, 12, 12, 13])
    prediction = np.array([[1.], [1.], [1.], [-1.]])
    truth = np.ones_like(prediction)
    r = score.signs(truth, prediction, games, 1e-10)
    assert r['positive']['rate'] == .5 and r['balanced'] is None
    assert score.grouped(games, prediction).mean() == 0.


def test_saved_results_provenance_and_score():
    data = json.loads((score.ROOT/'results.json').read_text())
    assert all(archive.digest(p) == val for p, val in data['pins'].items())
    a = data['audit']
    assert set(a['practice_launches']).isdisjoint(a['test_launches'])
    assert (a['practice_cues'], a['test_cues']) == (56, 37)
    assert score.summarize(data['rows'], 'stock') == data['stock']
    assert score.summarize(data['rows'], 'medium') == data['medium']
    assert not data['passes']
