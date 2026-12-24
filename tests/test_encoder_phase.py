import numpy as np

from scripts.continual import encoder_phase as phase, smooth_phase_score as smooth


def test_recover_known_time_shift_from_measured_history():
    curve = np.cumsum(np.ones((4, 6, 5))*.03, axis=1)
    q = np.zeros((4, 7, 5))
    for i in range(4):
        q[i, 1+i:] = curve[i, :6-i]
    like = phase.likelihood(q, curve)
    assert phase.choose(like, 'carry') == list(range(4))
    assert phase.choose(like, 'previous') == [0, 0, 1, 2]
    assert phase.choose(like[:2], 'carry') == phase.choose(like, 'carry')[:2]


def test_phase_scored_on_other_roster():
    rows, signals, _ = phase.inputs(set())
    stored = phase.load(phase.ROOT/'results.json', set())
    for r in rows:
        batch = phase.trial.experiment.choices(np.array(r['tape']))
        assert phase.trial.experiment.prior.stamp(batch) == r['stamp']
    for k, mode in [('switch', True), ('separate', False)]:
        assert stored[k] == phase.grade(rows, signals, mode)
    assert stored['separate']['stats']['carry']['legal'] == 516
    assert not stored['switch']['memory']


def test_preserve_integral_and_delayed_prefix():
    tape = np.random.default_rng(945).uniform(-.25, .25, size=(46, 5))
    for shift in range(4):
        new = smooth.job.adjust(tape, shift, 26.)
        np.testing.assert_array_equal(new[:6], tape[:6])
        np.testing.assert_array_equal(new[22:46-shift], tape[22+shift:])
        np.testing.assert_allclose(new[:22].sum(0), tape[:22+shift].sum(0))
        assert abs(new).max() <= .8


def test_matched_movement_grade():
    rows, old, _ = smooth.read(set())
    assert all(6 < r['n'] <= r['desired'] for r in rows)
    d = smooth.load(smooth.ROOT/'results.json', set())
    for k, v in smooth.grade(rows, old).items():
        assert d[k] == v


def test_all_constants_share_new_motion_decoder():
    from scripts.continual import phase_controls_score as controls
    rows, prior, _ = controls.read(set())
    d = controls.load(controls.ROOT/'results.json', set())
    previous = controls.load(controls.job.job.ROOT/'results.json', set())['scores']['plateau']
    for k in ('switch', 'separate'):
        assert controls.grade(rows, prior[k]) == d[k]
    for k in ('legal', 'stable', 'by_body', 'lost', 'saved', 'variation'):
        assert previous[k] == d['switch']['stats']['carry'][k]
