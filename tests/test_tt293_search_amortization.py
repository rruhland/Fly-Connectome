import numpy as np

from scripts.experimental.tt293_search_amortization import errors, features


def test_query_features_ignore_the_issued_window_and_current_plan_outcome():
    rng = np.random.default_rng(293)
    n,tick = 20,10
    before = rng.uniform(-.8,.8,(n,6)); after = before.copy()
    after[tick:] = rng.uniform(-.8,.8,after[tick:].shape)
    q = rng.normal(size=(n,5))
    note = dict(tick=tick,p=[.2,-.9,1.1],robust=0,chosen=None)
    old = dict(tick=tick-5,p=[.17,-.55,1.04])
    changed = dict(note,robust=2,chosen='native_plan',contact_delay_s=.1)
    assert np.array_equal(features(note,old,before,q,tick),features(changed,old,after,q,tick))


def test_window_metric_reports_first_command_even_if_mean_cancels():
    expected = np.zeros((1,4,5))
    actual = np.ones_like(expected)*np.array([.6,-.6,.5,-.5])[None,:,None]
    first,mean = errors(expected,actual)
    np.testing.assert_allclose(first,[.6]); np.testing.assert_allclose(mean,[0.])
