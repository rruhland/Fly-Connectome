import numpy as np

from scripts.experimental.tt136_action_value import Memory
from scripts.experimental.tt136_local_action_credit import public_key


def test_many_frames_from_one_success_do_not_create_independent_evidence():
    # The proposed zero command matches a real miss. Duplicating one successful
    # approach can never satisfy the two-movement requirement.
    states = np.zeros((6, 26))
    acts = np.zeros((6, 6))
    acts[1:, :5] = 0.5
    memory = Memory(
        states, acts, np.array([0, 1, 1, 1, 1, 1]), np.array([0, 1, 1, 1, 1, 1])
    )
    _, _, choice, changed = memory.predict(states[0], acts[0])
    assert not changed
    np.testing.assert_array_equal(choice, acts[0])


def test_bounded_correction_requires_separate_successes_and_an_actual_nearby_loss():
    states = np.zeros((5, 26))
    acts = np.zeros((5, 6))
    acts[1:, :5] = 0.5
    labels = np.array([0, 1, 1, 1, 1])
    memory = Memory(states, acts, labels, np.arange(5))
    _, _, choice, changed = memory.predict(states[0], acts[0])
    assert changed
    np.testing.assert_allclose(choice, [0.32, 0.32, 0.32, 0.32, 0.32, 0])
    all_paid = Memory(states, acts, np.ones(5), np.arange(5))
    assert not all_paid.predict(states[0], acts[0])[-1]


def test_public_key_uses_only_current_and_already_observed_motion():
    q = np.arange(6, dtype=float)
    x = np.array([0.0, -0.8, 1.0, 0.1, -3.0, 1.0])
    stride = np.full(6, 0.1)
    history = (9, x.copy(), q - 0.02, q - 0.04, np.ones(6))
    key = public_key(x, q, q, history, stride, 0.02)
    np.testing.assert_allclose(key[:6], x)
    np.testing.assert_allclose(key[16:21], 0.5)
    np.testing.assert_allclose(key[21:], 0.2)
    assert public_key(None, q, q, history, stride, 0.02) is None
