import numpy as np

from scripts.continual import first_move as move, first_move_score as first
from scripts.continual import joint_pace as pace, joint_pace_score as second


LIMITS = np.array([[.08]*5, [-1.5]*5, [1.5]*5])


def test_prefix_does_not_see_remaining_time():
    rate = np.array([.035, -.061, .1, -.3, 0.])
    origin = np.array([1.45, .5, -.2, .1, -1.4])
    for fn in (move.prefix, pace.begin):
        full = fn(rate, 23, origin, LIMITS)[0]
        for n in range(1, 24):
            tape, end, *_ = fn(rate, n, origin, LIMITS)
            np.testing.assert_array_equal(tape, full[:n])
            np.testing.assert_allclose(origin+(tape*LIMITS[0]).sum(0), end)
            assert np.all((LIMITS[1] <= end) & (end <= LIMITS[2]))


def test_smooth_transfer_matches_terminal_pose_and_rate():
    code = np.array([.4, -.32, .13, -.35, .24, .018, -.04, .01, .005, -.003, .6])
    clock = 28.
    ref = np.zeros(5)
    for n in (4, 9, 20):
        rate = pace.approach(code, clock, n)
        start, q, velocity = pace.begin(rate, n, ref, LIMITS)
        tape = pace.finish(code, clock, ref, q, velocity, LIMITS)
        standard = pace.memory.decode(code, clock, ref, LIMITS)
        np.testing.assert_allclose(q+(tape[:27]*LIMITS[0]).sum(0), (standard[:27]*LIMITS[0]).sum(0))
        np.testing.assert_allclose(tape[27:], standard[27:], atol=1.e-13)
        assert abs(tape[0]-start[-1]).max() < .03


def test_joint_pace_never_uses_own_label():
    samples = [dict(id=i, leg=1, key=[i/10.]*6, lead=10, panel=int(i >= 9)) for i in range(11)]
    labels = {(i, 1): dict(f=[0., 1., .5], code=[.3]*5+[0.]*6) for i in range(11)}
    a = pace.predict(samples, labels)
    labels[9, 1]['code'][0] = -.9
    samples[9]['lead'] = 20
    b = pace.predict(samples, labels)
    assert a[9, 1]['pred'] == b[9, 1]['pred']
    assert a[10, 1]['pred']['carry'] != b[10, 1]['pred']['carry']
    assert a[10, 1]['pred']['fixed'] == b[10, 1]['pred']['fixed']


def test_paired_controls_preserve_all_strokes():
    for module in (first, second):
        rows, _ = module.read(set())
        d = module.load(module.ROOT/'results.json', set())
        assert not d['mismatch']
        assert sum(r['active'] for r in rows) == 30
        for k, value in module.grade(rows).items():
            assert d[k] == value
        assert d['summary']['all']['original']['legal'] == 89
        assert d['summary']['all']['original']['stable'] == 84
        for r in rows:
            assert r['displacements'][0] == [0.]*5
            assert r['displacements'][1] == r['displacements'][2] == r['displacements'][7]
