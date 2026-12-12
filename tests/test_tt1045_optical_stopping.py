"""Causal checks for the timing-only policy on the TT995 field."""
import numpy as np

from scripts.experimental import tt1045_optical_stopping as timing


def packet(tau):
    return [0., -1.53+tau*4/60, 1.1, 0., -4., .8]


def test_skipped_thresholds_and_no_redecision():
    gate = timing.Stop(timing.fixed(2))
    assert not gate.observe(5, packet(7))
    assert not gate.observe(6, None)
    assert not gate.observe(7, packet(10))
    assert not gate.observe(8, packet(8.3))
    assert gate.choice is None and gate.index == 2
    assert gate.observe(9, packet(6.8))
    assert gate.choice == 2
    assert gate.observe(10, packet(5.5))
    assert [t for t, _ in gate.trace] == [8, 8, 9]


def test_terminal_release_and_departure():
    gate = timing.Stop(timing.fixed(len(timing.LEVELS)-1))
    departure = packet(3)
    departure[4] = 4.
    assert not gate.observe(19, departure)
    assert gate.observe(20, packet(4))
    assert gate.choice == len(timing.LEVELS)-1


def test_backwards_fit_learns_when_waiting_pays():
    keys = np.ones((20, 3, 2))
    keys[10:, :, 1] = -1.
    y = np.array([[0, 1, 0]]*10 + [[1, 0, 0]]*10)
    w = timing.train(keys, y)
    # Both groups prefer the first control to the last or tie there. For
    # the first group waiting one control earns the better middle return.
    assert keys[0, 0] @ w[0] < 0 < keys[-1, 0] @ w[0]
    assert keys[0, 1] @ w[1] > 0


def test_held_game_cannot_change_its_fit():
    rng = np.random.default_rng(1045)
    groups = np.repeat(np.arange(4), 3)
    keys = rng.normal(size=(12, 7, 6))
    y = rng.integers(2, size=(12, 7))
    original = timing.crossfit(keys, y, groups)
    keys[:3] += 4
    y[:3] = 1-y[:3]
    altered = timing.crossfit(keys, y, groups)
    np.testing.assert_array_equal(original[:3], altered[:3])
    assert np.any(original[3:] != altered[3:])
