import numpy as np
from scripts.continual.servo_flow import Flow, H, state, sample


def test_contracting_field_moves_toward_demonstration():
    key = np.ones(7)
    here = state(None, np.ones(5), np.ones(5))
    row = sample(key, True, [here], [np.zeros(5)])
    displaced = state(None, np.full(5, 1.06), np.full(5, 1.06))
    for blind in (False, True):
        motor = Flow([row]*16, key, np.full(5, .1), blind)
        np.testing.assert_allclose(motor.step(0, displaced), 0. if blind else -.1)
        np.testing.assert_array_equal(motor.step(H, displaced), np.zeros(5))


def test_new_camera_evidence_matters_before_departure():
    key = np.ones(7)
    def packet(x):
        return state([x,0,1,0,-3,0], np.zeros(5), np.zeros(5))
    rows = [sample(key, True, [packet(x)], [np.full(5,x)]) for x in (-.1,.1)]*8
    motor = Flow(rows, key, np.ones(5))
    assert (motor.step(0, packet(-.1)) < 0.).all()
    assert (motor.step(0, packet(.1)) > 0.).all()
    np.testing.assert_allclose(motor.step(0, state(None, np.zeros(5), np.zeros(5))), 0., atol=1e-12)


def test_reward_separates_opposing_rates():
    key = np.ones(7)
    obs = state(None, np.zeros(5), np.zeros(5))
    rows = [sample(key, x > 0., [obs], [np.full(5,x)]) for x in (-.2,.2)]*8
    assert (Flow(rows, key, np.ones(5)).step(0, obs) > .15).all()
