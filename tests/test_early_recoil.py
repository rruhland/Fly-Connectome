import numpy as np
import pytest
from scripts.continual import early_recoil as decision


def test_unreadable_preserves_preparation():
    x = np.ones((8,35))
    batch = decision.command(x,2*x,3*x,np.arange(8),None,None)
    np.testing.assert_array_equal(batch[3],2*x)
    np.testing.assert_array_equal(batch[-1],x)


def test_revision_only_after_delivery():
    x = np.ones((6,35))
    for r in (.54,.58,.62):
        y = decision.command(x,2*x,3*x,np.arange(6),2.5,r)
        np.testing.assert_array_equal(y[3,:3],2*x[:3])
        assert np.all(y[3,3:]==(2. if r<.58 else 3.))
        assert np.allclose(y[4,3:],2+(r-.54)/.08)
    with pytest.raises(ValueError):
        decision.command(x,2*x,3*x,np.arange(5),2.5,.65)


def test_sensor_absence():
    assert decision.cue([])==(None,None)
