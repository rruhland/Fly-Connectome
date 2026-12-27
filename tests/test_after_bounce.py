"""CL1837. Public prefix, safety bounds, accounting and negative controls."""
import json

import numpy as np
import pytest

from scripts.continual import after_bounce as policy
from scripts.continual import after_bounce_innovation as test
from scripts.continual import after_bounce_score as score


def packets():
    return [[.1, .1, 1., .1, -3., -.4]]*4 + [
        [.1, -.4, .8, .1, -3., 1.2],
        [.1, -.45, .815, .1, -3., 1.],
        [.1, -.50, .840, .1, -3., 1.7]]


def guarded(seq):
    yield from seq
    raise AssertionError('future packet read')


def test_consumes_through_the_selected_packet_only():
    k, f, key = policy.sight(guarded(packets()[:6]))
    assert k == 5 and f.shape == (6,) and key.shape == (9,)
    assert f[2] > 5./60.
    tick, old, fresh, first, innovation = test.renewal(guarded(packets()))
    np.testing.assert_array_equal(first, f)
    assert tick == 6 and old == k and innovation > .1
    assert not np.array_equal(fresh, f)


@pytest.mark.parametrize('corrupt', (None, [0., -.41, .809, 0., 2., .5], [0., -.4, .8, 0., -3., 0.]))
def test_rise_requires_adjacent_inward_velocities(corrupt):
    track = packets()[:6]
    track[4] = corrupt
    assert policy.sight(track) is None


def test_rejects_no_fall_and_nonincreasing_pair():
    track = packets()[:6]
    assert policy.sight([None]*4+track[4:]) is None
    track[5][2] = track[4][2]
    assert policy.sight(track) is None


def test_extrapolation_alone_does_not_renew_a_sample():
    seq = packets()[:6]
    for _ in range(4):
        v = np.array(seq[-1][3:])
        v *= 1.-.13*np.linalg.norm(v)/60.
        v[2] -= 9.81/60.
        seq.append([.1, -.6, .85, *v])
    assert test.renewal(guarded(seq)) is None


def test_prior_and_calibration_arms_are_independent():
    m = policy.Residual()
    sample = policy.sight(packets())
    _, f, _ = sample
    m.observe(None, f)
    m.observe(sample, None)
    assert not m.n
    initial = m.read(sample)
    m.observe(sample, f+policy.SCALE)
    memories = policy.memories(m)
    memories['carry'].observe(sample, f-policy.SCALE)
    assert m.n == memories['reset'].n == memories['fixed'].n == 1
    assert memories['carry'].n == 2 and memories['cold'].n == 0
    np.testing.assert_array_equal(initial, f)
    np.testing.assert_array_equal(memories['fixed'].read(sample), m.read(sample))
    assert np.all(memories['fixed'].read(sample) > initial)


def test_most_recent_optical_query_has_priority_without_label():
    f = np.ones(6)
    r = dict(gain=.5, weight=.2, changed=True, delta=[1.]*6)
    np.testing.assert_allclose(policy.early(f, r), 1.1)
    r['advance'] = [dict(forecast=[3.]*6), dict(forecast=[4.]*6)]
    np.testing.assert_array_equal(policy.early(f, r), [4.]*6)
    r['later'] = [-7.]*6
    np.testing.assert_array_equal(policy.early(f, r), [4.]*6)


def test_tangent_projection_respects_locked_joints_and_dead_band():
    jac = np.vstack((np.eye(3, 5), np.zeros((3, 5))))
    low = -.10*np.ones(5)
    high = np.array([.01, .1, .1, .1, .1])
    n = np.array([0., 1., 0.])
    offset = policy.offset(jac, n, np.array([.12, 0., -.09]), low, high)
    assert offset[0] == high[0] and offset[2] < 0
    assert np.all(offset >= low) and np.all(offset <= high)
    np.testing.assert_array_equal(policy.offset(jac, n, np.array([.065, 0., 0.]), low, high), np.zeros(5))


def test_movement_preserves_prefix_and_drive_and_obeys_bounds(monkeypatch):
    class Arm:
        def tangent(self, q):
            return np.vstack((np.eye(3, 5), np.zeros((3, 5))))
    limits = np.array([[.08]*5, [-2.]*5, [2.]*5])
    ref = np.zeros((47, 5))
    cmd = np.zeros((46, 5))
    monkeypatch.setattr(policy, 'crossing', lambda *args: (
        14.5, ref[14], np.array([0., 1., 0.]), np.array([.21, 0., 0.])))
    args = Arm(), np.zeros(3), cmd, limits, ref, ref, np.zeros(6)
    a, info = policy.feedback(*args, 7)
    b, mirror = policy.feedback(*args, 7, reverse=True)
    assert info['changed'] and info['end'] == 13
    assert np.any(a[7:13] != 0) and np.all(a[:7] == 0) and np.all(a[13:] == 0)
    assert np.all(abs(a) <= .8)
    np.testing.assert_array_equal(a, -b)
    assert policy.feedback(*args, 10)[0] is cmd


def test_paired_omission_uses_whole_launch():
    def record(i, j, old, new):
        return dict(i=i, j=j, index=dict(base=0, new=1), wins=[[old, new]]*9)
    out = score.contrast([record(0, 1, 0, 1), record(0, 2, 0, 1),
                          record(1, 1, 1, 0), record(2, 1, 0, 1)], 'new')
    assert out['net'] == 2 and out['omit'] == 0
    assert out['losses'] == 1 and out['gains'] == 3


def test_archived_predictions_and_outcomes_reconstruct():
    rows = score.read(score.OUT)['rows']
    d = json.loads(score.RESULT.read_bytes())
    summary = score.summarize(rows)
    for field in ('stats', 'optical', 'reissued', 'changed', 'eligible'):
        assert d[field] == summary[field]
    assert not d['advance'] and not d['retained']
    assert d['stats']['base']['legal'] == 156 and d['n'] == 180
    for r in rows:
        k = r['k']
        if k is not None:
            assert k < r['learned_at']
            assert all(np.array_equal(tape[:k], r['tapes'][0][:k]) for tape in r['tapes'])


def test_renewal_compares_the_same_clock():
    data = score.read(test.TRIALS)
    for r in data['rows']:
        if r['k'] is not None:
            assert r['delay'] >= 1 and r['k'] < r['learned_at']
            assert all(np.array_equal(tape[:r['k']], r['tapes'][0][:r['k']]) for tape in r['tapes'])
        else:
            assert len(r['tapes']) == 1


def test_filter_is_displacement_constrained_and_does_not_rewrite_boundaries():
    from scripts.continual import after_bounce_travel as travel
    rng = np.random.default_rng(1837)
    tape = rng.normal(size=(46, 5))*.04
    corrected = travel.filter_rates(tape, 9, 18)
    np.testing.assert_array_equal(corrected[:9], tape[:9])
    np.testing.assert_array_equal(corrected[18:], tape[18:])
    np.testing.assert_allclose(corrected.sum(0), tape.sum(0), atol=1.e-12)
    assert np.linalg.norm(np.diff(corrected, n=2, axis=0)) < np.linalg.norm(np.diff(tape, n=2, axis=0))


def test_challenge_reissue_and_controls():
    from scripts.continual import after_bounce_challenge as challenge
    data = challenge.read(challenge.OUT)
    report = json.loads(challenge.RESULTS.read_bytes())
    actual = challenge.summarize(data['rows'])
    assert actual['stats'] == report['stats']
    assert report['n'] == 228 and not report['advance']
    for r in data['rows']:
        assert r['tapes'][r['index']['base']] == r['tapes'][0]
        if r['renewal'] is not None:
            for k in ('delayed', 'fresh', 'stalled'):
                tape = r['tapes'][r['index'][k]]
                assert tape[:r['renewal']] == r['tapes'][0][:r['renewal']]


def test_historical_gain_is_not_evidence_of_measured_table_contact():
    from scripts.continual import after_bounce_timing as timing
    rows = json.loads(timing.REPORT.read_bytes())['rows']
    assert timing.FIGURE.read_text() == timing.render(rows)
    before = [r for r in rows if r['lag'] < 0 and r['change'] > 0]
    assert len(before) == 1
    assert before[0]['height'] < .78 < before[0]['late']


def test_filtered_trials_reconstruct_from_the_preceding_decision():
    from scripts.continual import after_bounce_travel as travel
    rows = travel.read(travel.OUT)['rows']
    summary = json.loads(travel.RESULT.read_bytes())
    for group, path in [('main', test.TRIALS), ('other', travel.challenge.OUT)]:
        branch = [r for r in rows if r['group'] == group]
        assert travel.summary(branch, travel.read(path)['rows']) == summary[group]
