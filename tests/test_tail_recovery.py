import numpy as np
from scripts.continual.tail_recovery import COUNT, terminal


def change(e, k=0, q=None, v=None, measured=False):
    ref = -np.asarray(e)*COUNT
    pos = ref if q is None else np.asarray(q)*COUNT
    old = pos if v is None else pos-np.asarray(v)*COUNT
    stride = np.full(3, 5.2/60)
    return terminal(k, np.zeros(3), ref, pos, old, stride, measured)*stride/COUNT


def test_preserves_large_speed_and_stops_at_boundary():
    u = change([90., -50., 34.])
    np.testing.assert_allclose(u, [.8*5.2/60/COUNT, -16., 8.])
    np.testing.assert_allclose(change([90., -50., 34.], 1), [u[0], -16., 0.])


def test_only_terminal_uses_measured_displacement():
    e = [90, -8, 10]
    np.testing.assert_allclose(change(e), [.8*5.2/60/COUNT, -4, 5])
    np.testing.assert_allclose(change(e, v=[0, -20, 0], measured=True), [.8*5.2/60/COUNT, 2, 5])
    assert change([0, .2, -.8])[1] == .2


def test_terminal_bounds_no_odd_small_writes():
    for x in (-34., -21., -1., 0., 10., 34.):
        e = np.full(3, x)
        u = change(e, v=[100., -100., 0.], measured=True)
        assert abs(u).max() <= 8. + 1.e-10 and abs(e-u).max() <= 34. + 1.e-10
        np.testing.assert_equal(change(e, 1, v=[100., -100., 0.], measured=True), np.zeros(3))


def test_movement_uses_arrival_history():
    from scripts.continual.tail_recovery_score import motion
    path = np.array([0., .1, .2, .1, 0.])[:, None]
    m = motion(path)
    assert m["turns"] == 1
    np.testing.assert_allclose(m["path"], .2)
    np.testing.assert_allclose(m["speed"], 6.)
    assert m["jerk_speed"] > 0


def test_early_interrupt_is_distinct():
    from scripts.continual.tail_recovery_score import grade
    data = np.zeros((12, 2, 5))
    data[7, 0, 1] = .04
    g = grade(data, np.zeros(5))
    assert g["early"] > 1 and g["cue"] == 0
    assert g["spare"] == 3 and g["over"] == 1
