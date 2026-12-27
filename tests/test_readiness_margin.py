import numpy as np

from scripts.continual import readiness_margin_plot as plot


def test_shared_openings_and_metrics():
    series = plot.data()
    rest, n, high = series['prior']
    assert rest.shape == (4, 6)
    assert n.shape == (24, 13)
    for k, (level, score, stricter) in series.items():
        np.testing.assert_array_equal(level[:, 0], rest[:, 0])
        np.testing.assert_array_equal(score[::6], n[::6])
        np.testing.assert_array_equal(stricter[::6], high[::6])
        assert (score >= stricter).all()
        if k != 'prior':
            assert (level[:, 1:].mean(1) < rest[:, 1:].mean(1)).all()


def test_offset_minimum_prevents_changing_the_time_per_contact():
    series = plot.data()
    _, n, high = series['adapt']
    assert (n[:, 6] >= 2).sum() == 13
    assert (high[:, 6] >= 2).sum() == 11
    assert (n.min(1) >= 2).sum() == 9
    assert (high.min(1) >= 2).sum() == 9
    assert np.median(n.min(1)) == 1
