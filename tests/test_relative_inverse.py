import numpy as np

from scripts.continual import relative_inverse as m


def test_future_matches_full_convolution_and_persistent_effect():
    rng = np.random.default_rng(1550)
    h = rng.normal(size=(3, m.TAPS))
    u = rng.integers(-8, 9, (32, 3))
    taps = np.zeros_like(h)
    for v in u:
        m.advance(taps, v)
    actual = m.future(h.cumsum(1), taps, u.sum(0))
    wanted = [np.convolve(v, b).cumsum()[len(v)-1:len(v)+m.HORIZON] for v, b in zip(u.T, h)]
    np.testing.assert_allclose(actual, wanted, atol=1e-11)


def test_inverse_shrinks_first_action_on_faster_joint_and_transfers():
    usual = np.zeros((3, m.TAPS))
    usual[:, 1] = .5
    state = m.Dynamics(usual)
    actor = m.Movement(usual, state, np.zeros(3))
    actor.receive([0, 0, 0])
    np.testing.assert_array_equal(actor.write(np.full(3, 7.), 7), [7, 7, 7])
    actor.receive([0, 0, 0])
    actor.hold()
    actor.receive([7, 3.5, 3.5])
    fitted = (64 * .5 + 49) / (64 + 49)
    adjusted = round(7 * (3 * fitted * .5 + .25) / (3 * fitted**2 + .25))
    assert adjusted < 7
    for expected in ([adjusted, 7, 7], [7, adjusted, 7]):
        fresh = m.Movement(usual, state, np.zeros(3))
        fresh.receive([0, 0, 0])
        np.testing.assert_array_equal(fresh.write(np.full(3, 7.), 7), expected)
        state.exchange()


def test_bounds_feasible_through_phase_handover():
    rng = np.random.default_rng(1550)
    for origin in (np.full(3, -14), np.zeros(3), np.full(3, 6)):
        position = np.zeros(3)
        previous = np.zeros(3)
        for j in range(400):
            limit = 7 if j < 20 else 4
            delta = m.bounded(rng.integers(-30, 31, 3), position, previous, origin, limit)
            assert np.max(abs(delta)) <= 8 and np.max(abs(delta - previous)) <= limit
            position += delta
            previous = delta
            assert max(np.max(abs(position + origin)), np.max(abs(position))) <= 34


def test_unchanged_on_matching_arm_and_future_input_cannot_change_prefix():
    rng = np.random.default_rng(1550)
    h = rng.uniform(.01, .2, (3, m.TAPS))
    state = m.Dynamics(h)
    actor = m.Movement(h, state, np.zeros(3), learn=False)
    last = np.zeros(3)
    for i in range(48):
        actor.receive(rng.integers(-15, 16, 3))
        delta = m.bounded(rng.integers(-20, 20, 3), last, actor.commands[:, 0], actor.origin, 4)
        last += delta
        np.testing.assert_array_equal(actor.write(delta, 4), last)
    assert state.updates == 0
