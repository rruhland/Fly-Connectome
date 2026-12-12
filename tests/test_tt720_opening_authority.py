import numpy as np

from scripts.experimental import tt720_opening_authority as T


def test_perturbations_pair_each_early_and_late_trial():
    d = T.probes()
    assert d.shape == (16, 10, 5)
    np.testing.assert_array_equal(d[:8], -d[8:])
    assert np.max(np.abs(d)) == .16
    assert not np.any(d[:2, 5:])
    assert not np.any(d[2:4, :5])
    assert np.all(d[4:8])
