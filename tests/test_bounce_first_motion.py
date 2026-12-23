import numpy as np

from scripts.bouncing.first_motion_audit import onset
from scripts.continual.bounce_first_motion import FirstMotion


def test_only_completed_samples_share_first_step():
    policy = FirstMotion()
    step = np.radians([-.6,-.4,-1.])
    vertical = np.array([-.20,-.30,-.21])
    room = np.radians([3.,3.,3.])
    def run():
        return policy.apply(step,vertical,room)
    policy.observe(step,np.radians([0.,-.4,-.3]),.10)
    policy.observe(step,np.radians([0.,-.4,-.3]),.20)
    np.testing.assert_equal(run(),step)
    policy.observe(step,np.radians([0.,-.4,-.3]),.10)
    offered = run()
    assert step[1]>offered[1]>=np.deg2rad(-1.75)
    assert step[0]<offered[0]<0.
    np.testing.assert_allclose(offered.sum(),step.sum(),atol=1.e-12)
    assert offered[2]==step[2]
    room[1] = -step[1]
    np.testing.assert_equal(run(),step)


def test_pitch_redistribution_cannot_trigger_or_reverse_a_joint():
    policy = FirstMotion()
    for _ in range(2):
        policy.observe(np.radians([-.2,-.2,-.7]),np.radians([0.,-.4,-.1]),.1)
    vertical = np.array([-.20,-.30,-.21])
    for step in (np.zeros(3),np.radians([.4,0.,-.4]),np.radians([-.2,-1.75,-.5])):
        np.testing.assert_equal(policy.apply(step,vertical,np.ones(3)),step)


def test_onset_requires_motion_twice_from_same_axis():
    times = np.arange(6)/30
    q = np.zeros((6,3))
    q[2,0],q[3,1] = -.44,-.33
    assert onset(times,q) is None
    q[4,1] = -.4
    assert onset(times,q)==100
