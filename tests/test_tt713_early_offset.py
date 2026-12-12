import numpy as np

from scripts.experimental import tt713_early_offset as T


def test_online_regression_matches_batch_and_forecasts_before_update():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(31, 9))
    y = rng.normal(size=(31, 4))
    learner = T.Learner(x[:0], y[:0])
    predictions = learner.run(x, y)
    np.testing.assert_array_equal(predictions[0], np.zeros(4))
    for i in (1, 12, 30):
        fit = T.Learner(x[:i], y[:i])
        np.testing.assert_allclose(predictions[i], x[i] @ fit.w, atol=1.e-12)
    np.testing.assert_allclose(learner.w, T.Learner(x, y).w, atol=1.e-12)


def test_offset_prediction_ignores_later_sights_and_uses_latest_available():
    a = dict(q=[0.] * 6, ref=[0.] * 6, x=[0., -.9, .9, .2, -3.7, .3])
    h = [a] * 19 + [dict(a, x=None)]
    expected = T.features(h, 5)
    np.testing.assert_array_equal(T.features(h + [dict(x=None)], 5), expected)
    assert np.isfinite(expected).all()


def test_measures_signed_direction_separately_from_magnitude():
    target = np.array([[.07, 0., 0., .07], [0., 0., .01, .01]])
    estimate = target.copy()
    estimate[0, 0] *= -1
    metrics = T.assess(estimate, target, np.array([True, False]))
    assert metrics['caught'] == metrics['rim'] == 1
    assert metrics['aligned'] == metrics['aligned_caught'] == 0
