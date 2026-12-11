import numpy as np

from scripts.experimental.tt604_pulse import normal_axis, Pulse


def test_gap_rate_uses_encoder_response_and_off_center_rotation():
    p = np.zeros(3)
    b = np.array([0., .2, .1])
    n = np.array([0., 1., 0.])
    jp = np.eye(3,5)
    jn = np.zeros((3,5))
    jn[2,4] = 1.
    response = np.diag([1., 2., 3., 4., 5.])
    gap, axis = normal_axis(b,p,n,jp,jn,response)
    assert gap == .2
    expected = np.array([0.,2.,0.,0.,-.5])
    np.testing.assert_allclose(axis, expected/np.linalg.norm(expected))
    gap2, axis2 = normal_axis(b,p,-n,jp,-jn,response)
    assert gap == gap2
    np.testing.assert_array_equal(axis, axis2)


def test_pulse_stays_off_without_incoming_vision():
    u = np.arange(6)*.07
    pulse = Pulse(1)
    for x in [None, np.ones(6)]:
        assert pulse(None,x,None,None,None,None,None,u,None) is u
    assert pulse.issued == []
