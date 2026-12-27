import numpy as np

from scripts.continual import learned_drift as motor


def frame(t, y, v=1):
    p = {"t": t, "y": y, "vz": v}
    return {"obs": {"samples": [p]}, "choice": {"originalH": 5.}}


def test_trace_needs_two_distinct_times_and_ignores_late_changes():
    frames = [frame(0, .02, -1), frame(.1, .03), frame(.1, .04), frame(.14, .034),
              frame(.18, .022), frame(.23, .13)]
    now, score = motor.trace(frames)
    np.testing.assert_allclose(now, np.tanh([0, 0, 0, 1, -1, -1]))
    assert motor.update(.2, score) == .5*(.2+score)
    assert motor.update(.2, None) == .2
    assert motor.trace(frames[:3])[1] is None


def test_latest_history_cannot_affect_earlier_rates():
    f = [frame(0, .02), frame(.03, .022), frame(.06, .01)]
    old = .24
    z, nxt = motor.design({"frames": f}, old)
    np.testing.assert_array_equal(z[:2], motor.design({"frames": f[:2]}, old)[0])
    assert nxt != old
    assert motor.design({"frames": []}, old)[1] == old
    w = np.arange(24).reshape(8, 3)
    prior, full, fresh, reverse, memory = z @ motor.actors(w)
    np.testing.assert_allclose(prior, 0)
    np.testing.assert_allclose(full, fresh+memory)
    np.testing.assert_allclose(reverse, fresh-memory)
    np.testing.assert_array_equal(full[0], memory[0])
