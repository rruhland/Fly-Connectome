import numpy as np
import pytest

from scripts.continual import motion_ready as m, motion_ready_score as audit


def test_moment_matches_independent_convolution():
    # This test sums the mechanical consequences explicitly. The readout has
    # no future trajectory, only a geometric series and the taps.
    rng = np.random.default_rng(1503)
    h = rng.uniform(-.1, .3, size=(3, 8))
    mode = m.Mode(dict(w=12, d=1.9, gain=.43), h)
    u = rng.integers(-3, 3, size=(10, 5))
    q = rng.integers(-3, 3, size=(11, 5))
    for row in q:
        mode.read(row)
    n = 7
    remaining = np.array([5., -7., 11.])

    def residue(adjustment):
        increments = np.tile(remaining/n, (n, 1))
        increments[0] += adjustment
        increments[1:] -= adjustment/(n-1)
        series = np.vstack([np.diff(u[:, 1:4], axis=0), increments])
        dz = np.array([np.convolve(x, y) for x, y in zip(series.T, h, strict=True)]).T @ m.LEVER
        z = np.r_[np.diff(q[:, 1:4] @ m.LEVER), dz[len(u)-1:]]
        return sum(x * mode.p**(n-1-i) for i, x in enumerate(z, -(len(q)-1)+1))

    z = residue(np.zeros(3))
    b = np.array([residue(x)-z for x in np.eye(3)])
    direction = np.clip(-mode.gain * (b.conj()*z).real/(.05+np.vdot(b, b).real), -2., 2.)
    np.testing.assert_allclose(mode.shift(u, n, remaining), direction, atol=1.e-10)


def test_monotone_and_exact_even_with_noisy_encoders():
    rng = np.random.default_rng(9)
    for _ in range(16):
        start, goal = rng.integers(-25, 26, size=(2, 5))*m.STEP
        actor = m.Return(goal, [(start, start)], model=dict(w=15, d=1, gain=1), taps=np.ones((3, 8))*.125)
        x = [start]+[actor.action(rng.integers(-25, 26, 5)*m.STEP) for _ in range(45)]
        du = np.diff(x, axis=0)
        assert abs(du).max() <= 2*m.STEP
        assert np.all(du*(goal-start) >= 0)
        np.testing.assert_array_equal(x[actor.duration:], np.tile(goal, (len(x)-actor.duration, 1)))


def test_same_response_with_zero_optical_gain_and_no_motion():
    start = np.zeros(5)
    for goal in (start, np.arange(-2, 3)*m.STEP):
        base = m.Return(goal, [(start, start)])
        online = m.Return(goal, [(start, start)], model=dict(w=7.5, d=1.3, gain=0), taps=np.ones((3, 8)))
        assert [base.action(start) for _ in range(30)] == [online.action(start) for _ in range(30)]


def test_limits_and_infeasible_deadline():
    x = np.zeros(5)
    for target in (x+35*m.STEP, x+.25*m.STEP, x+np.nan, x[:3]):
        with pytest.raises(ValueError):
            m.Return(target, [(x, x)])
    with pytest.raises(ValueError):
        m.Return(x+32*m.STEP, [(x, x-32*m.STEP)])


def test_blade_catches_late_motion_after_quiet_window():
    clock = np.linspace(-1.5, 0, 991)
    x = np.zeros((len(clock), 3))
    x[-1, 0] = .0012
    result = audit.blade(x, clock, 30)
    assert result['flag']
    assert result['windows'][0] == [0, 0]
    assert result['windows'][-1][0] == pytest.approx(1.2)
    assert result['speed'] == pytest.approx(1.2*660)


def test_decision_uses_measured_motion_after_the_last_write():
    zero = np.zeros(5)
    step = np.array([0, 1, 1, 1, 0])*m.STEP
    h = np.zeros((3, 8))
    h[:, 2] = 1
    def next_move(speed):
        actor = m.Return(np.array([0, 19, -14, -5, 0])*m.STEP, [(zero, zero)], model=dict(w=10., d=1., gain=.8), taps=h)
        return actor.action(step*speed)
    assert next_move(-3) != next_move(3)


def test_public_return_and_common_windows_in_saved_comparison():
    import gzip
    import json
    archive = audit.ROOT/'results.json.gz'
    data = json.loads(gzip.decompress(archive.read_bytes()))
    audit.check(data)
    assert [r['seed'] for r in data['rows']] == list(range(117501, 117537))
    assert sum(r['held'] for r in data['rows']) == 4
    for row in data['rows']:
        for result in row['roles'].values():
            assert len(result['blade']['windows']) == 13
    assert not data['report']['passed']
