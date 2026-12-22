import numpy as np
import pytest

from scripts.continual.bounce_time import Clock


def test_causal_projection():
    clock = Clock()
    def point(t):
        return np.array([.8*t, .02, 2-4.905*t*t])
    for t in (0., .05, .1):
        clock.capture(t,point(t))
    assert clock.read(.18, True) == pytest.approx(point(.18))
    assert clock.read(.14, False) == pytest.approx(point(.1))
    assert len(clock.samples) == 3
    assert clock.read(.20,True) is None
    assert clock.read(.09,True) is None
    clock.capture(.15,None)
    assert clock.read(.16,True) is None
    with pytest.raises(ValueError):
        clock.capture(.12,point(.12))
