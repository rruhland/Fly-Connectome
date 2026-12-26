import numpy as np
import pytest
from scripts.continual import timed_intercept as player


@pytest.mark.parametrize('delay',range(5))
def test_quantized_shift(delay):
    lag = player.Lag()
    rng = np.random.default_rng(451)
    ref = np.cumsum(rng.uniform(-.04,.04,(50,5)),axis=0)
    for i,r in enumerate(ref):
        q = ref[max(0,i-delay)]
        selected = lag.observe(r,q)
    assert selected==delay and lag.count==49
    lag.clear()
    assert lag.observe(np.zeros(5),np.full(5,.23))==delay and lag.count==49


def test_revision_carries_missing_displacement():
    previous = np.zeros((46,5))
    new = np.full_like(previous,.18)
    changed = player.revise(previous,new,4)
    assert not changed[:4].any()
    np.testing.assert_allclose(changed[:8].sum(0),new[:8].sum(0))
    np.testing.assert_array_equal(changed[8:],new[8:])
    assert abs(player.revise(previous,4*new,4)).max()<=.8
    assert np.all(new==.18)


def test_no_update_from_idle():
    lag = player.Lag()
    for _ in range(10):
        assert lag.observe(np.zeros(5),np.ones(5))==0
    assert lag.count==0
    with pytest.raises(ValueError):
        lag.observe(np.zeros(3),np.zeros(5))
