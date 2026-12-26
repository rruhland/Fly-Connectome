import json

import numpy as np
import pytest

from scripts.continual import signed_response_archive as archive
from scripts.continual import signed_response_score as old, signed_response_state as state
from scripts.continual import signed_response_state_score as score


def test_state_input_order_and_units():
    q = np.array([[0.]*5, [.1]*5, [.3]*5])
    refs = np.array([[.4]*5, [.5]*5])
    x = state.features(q, refs, np.full(5, .1), True)
    np.testing.assert_allclose(x[:, :6], [[2., 2., 1., 1., .3, 1.]]*5)
    assert x.shape == (5, 60)
    assert np.all(x[:, 6:] >= 0.)
    np.testing.assert_array_equal(x[:, :6], state.features(q, refs, np.full(5, .1), False))


def test_recursive_prediction_and_training_range():
    w = np.zeros((5, 6))
    w[:, 0] = 1.
    response = state.Response(w, np.full(5, -.2), np.full(5, .2), False)
    prefix = np.zeros((5, 5))
    ref = np.zeros((3, 8, 5))
    ref[1, 5:, 3] = .5
    q = response.predict(prefix, ref, np.ones(5))
    np.testing.assert_allclose(q[1, 5:, 3], [.2, .4, .5])
    assert not q[[0, 2]].any()
    assert not q[:, :5].any()
    ref[2, 4, 3] = .01
    with pytest.raises(ValueError):
        response.predict(prefix, ref, np.ones(5))
    with pytest.raises(ValueError):
        response.predict(q[0, :6], ref, np.ones(5))


def test_fit_ignores_padding_and_observations_at_arrival():
    rng = np.random.default_rng(53)
    q = rng.normal(size=(3, 20, 5))
    rate = rng.uniform(-.5, .5, size=q.shape)
    limits = np.ones((3, 5))
    limits[1] = -1.
    cases = [archive.Practice(np.zeros(5), rate.copy(), q.copy(), [13, 15, 20], 19.),
             archive.Practice(np.zeros(5), rate.copy(), q.copy(), [20]*3, 13.)]
    a, count = state.train(cases, limits)
    assert count == 2*3*(13-5)
    for c in cases:
        c.rate[:, 12:] = 1e3
        c.q[:, 13:] = -1e4
    b, _ = state.train(cases, limits)
    for k in a:
        np.testing.assert_equal(a[k].weights, b[k].weights)
        np.testing.assert_equal(a[k].low, b[k].low)
        np.testing.assert_equal(a[k].high, b[k].high)


def test_reverse_split_and_diagnostic():
    first = json.loads((old.ROOT/'results.json').read_text())['audit']
    result = json.loads((score.ROOT/'results.json').read_text())
    assert all(archive.digest(p) == h for p, h in result['pins'].items())
    m = result['manifest']
    assert m['practice'] == first['test_launches']
    assert m['test'] == first['practice_launches']
    assert set(m['test']).isdisjoint(m['practice'])
    assert score.summarize(result['rows']) == result['stock']
    assert not result['passes']
    # Exploratory check plays no role in the pass decision.
    limit = result['max_practice_gap'][1]
    excursion = [r['exploratory']['measured']['max_gap'][1] > limit for r in result['rows']]
    error = [r['exploratory']['hinges']['max_abs_error'][1] > .25 for r in result['rows']]
    assert excursion == error and sum(error) == 8
