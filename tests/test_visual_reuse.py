import numpy as np
from scripts.continual import visual_reuse as sim


class Linear:
    def tangent(self,q):
        return np.vstack((np.eye(5)[:3],np.eye(5)[2:]))


def test_inferred_vertical_shift_preserves_orientation_more_than_free():
    q = np.zeros(5)
    z = sim.offset(Linear(),q,.03,'translated')
    other = sim.offset(Linear(),q,.03,'unconstrained')
    assert 0<z[2]<other[2]
    np.testing.assert_array_equal(-z,sim.offset(Linear(),q,.03,'reverse'))


def test_read_changes_only_future_rates_and_clips():
    ref = np.zeros(5)
    limits = np.array([[.08]*5,[-.5]*5,[.5]*5])
    policy = sim.Replay(Linear(),limits,ref,.35,'translated')
    u = np.full(5,.03)
    for _ in range(8):
        assert np.array_equal(policy.step(u),u)
    assert policy.step(u,.95)[2]==.8
    for i in range(25):
        assert np.max(abs(policy.step(u)))<=.8 and np.max(abs(policy.issued))<=.5


def test_nominal_replay_is_exact():
    u = np.ones(5)*.1
    limits = np.array([[.08]*5,[-.5]*5,[.5]*5])
    for role in sim.ROLES:
        player = sim.Replay(Linear(),limits,np.zeros(5),.1,role)
        for i in range(15):
            np.testing.assert_array_equal(player.step(u,.1 if i==4 else None),u)
