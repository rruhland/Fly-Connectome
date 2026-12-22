import numpy as np
import pytest

from scripts.bouncing.profile_score import Profile, Observer
from scripts.continual.bounce_servo import DEG


def test_profile_respects_acceleration_through_reversal_and_stops():
    drive = Profile(np.zeros(5), np.full(5,5.2/60))
    peak = 0.
    for t in range(200):
        old = drive.step.copy()
        target = np.full(5, .25 if t < 20 else -.17)
        action = drive.advance(target, 398, 5)
        assert np.max(abs(drive.step-old)) <= np.deg2rad(500*DEG)/3600+1.e-12
        assert np.max(abs(drive.step)) <= np.deg2rad(398*DEG)/60+1.e-12
        assert np.max(abs(action)) <= .8
        peak = max(peak,drive.q[0])
        if t == 20:
            assert drive.step[0] > 0.
    # 20 accelerating steps then 19 braking steps to zero.
    assert peak == pytest.approx(20**2*np.deg2rad(500*DEG)/3600)
    np.testing.assert_allclose(drive.q,target)
    np.testing.assert_allclose(drive.step,0.,atol=1.e-12)


def test_direct_and_acknowledged():
    drive = Profile(np.zeros(5),np.full(5,.1))
    goal = np.full(5,.081)
    for amount in (.8,.01,0.):
        np.testing.assert_allclose(drive.advance(goal,398,5,True),amount,atol=1.e-12)
    observer = Observer(drive.stride)
    observer.acknowledge(goal)
    observer.observe(2,drive.q,drive.q)
    with pytest.raises(AssertionError):
        observer.observe(4,drive.q,np.zeros(5))
