import numpy as np
from scripts.experimental import tt671_movement_pairs as T, tt671_report as report


def test_opposite_movement_variation_uses_stable_signs():
    rng = np.random.default_rng(671)
    a = rng.normal(size=(80,50))
    axes,fraction = T.axes(a,4)
    assert 0<fraction<1
    assert np.all(axes[np.arange(4),np.argmax(abs(axes),axis=1)]>0)
    moves = T.extend(axes)
    assert moves.shape==(9,10,5)
    assert not moves[0].any()
    np.testing.assert_array_equal(moves[1:5],-moves[5:])


def test_preparation_must_expand_legal_support():
    y = np.zeros((148,6,9,3))
    y[:145,0,1,1:] = 1.
    assert not report.summary(y)["advance"]
    y[:4,0,1,1:] = 0.
    y[:4,1,2,1:] = 1.
    assert report.summary(y)["advance"]
