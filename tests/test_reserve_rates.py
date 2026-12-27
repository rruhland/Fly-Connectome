import numpy as np
import pytest
from scripts.continual import reserve_rates as actor


def test_missing_and_weak_signals_keep_earlier_preparation():
    x = np.arange(350).reshape(10,35)
    w = np.ones((2,actor.SIZE))
    for a,b in ((None,None),(.57,1.2)):
        np.testing.assert_array_equal(actor.recover(x,7.,3,a,b,w)[0],x)
    assert actor.sample([],list(x))==(10,None,None)


def test_no_revision_before_first_public_cue():
    x = np.ones((10,35))
    w = np.ones((1,actor.SIZE))
    y = actor.recover(x,7.,3,.58,1.3,w)[0]
    np.testing.assert_array_equal(y[:3],x[:3])
    assert not np.array_equal(y[3],x[3])
    with pytest.raises(ValueError):
        actor.recover(x,7.,3,.61,np.nan,w)


def test_comparison_keeps_the_original_rates():
    x = np.ones((10,35))
    w = np.zeros((1,actor.SIZE))
    y = actor.recover(x,7.,3,.66,1.08,w)
    np.testing.assert_array_equal(y,actor.learned.rates(x,7.,3,w[:,:-3]))
