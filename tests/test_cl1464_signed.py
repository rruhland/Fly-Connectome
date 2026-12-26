from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import cl1464_forks as grade, cl1464_signed as motor


def test_clip_both_bounds_and_rate():
    x = motor.constrain(np.array([-50,56,50]),np.array([-12,29,-9]),np.array([16,-12,-19]))
    np.testing.assert_array_equal(x,[-18,22,-1])


def test_sensor_tracks_only_past_writes():
    p = np.zeros(142)
    p[31:58] = np.ones(27)
    p[58:106:4] = np.arange(12)*30
    reader = grade.Sensor(p,[3,4,5])
    np.testing.assert_array_equal(reader.read(),[3,4,5])
    reader.write([11,12,13])
    np.testing.assert_array_equal(reader.read(),[3,4,5])
    reader.write([11,12,13])
    np.testing.assert_array_equal(reader.read(),[11,12,13])


def test_current_scoring():
    h = np.zeros((3,4,5))
    h[:,:,0:2] = [.051,.045]
    h[0,1,0] = .05
    h[1,2,1] = .0449
    assert grade.outcome(h)['runs']==[0,1,3]


def test_reject_non_policy_role():
    with pytest.raises(ValueError):
        motor.Signed(None,'recorded',[0,0,0])
