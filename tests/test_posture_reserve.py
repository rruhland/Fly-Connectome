"""Contracts and retained evidence for the CL1940 isolated-recovery study."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import posture_reserve_score as score
from scripts.continual.posture_reserve_score import panel, native, prior, policy, digest, read


def test_protocol_inputs():
    assert digest(panel.PLAN) == panel.LOCK
    assert digest(native.PLAN) == native.LOCK
    report = json.loads(score.REPORT.read_bytes())
    assert all(not Path(f).is_absolute() and digest(f) == h for f, h in report['pins'].items())


def test_optical_practice():
    with np.load(native.BANK) as z:
        np.testing.assert_array_equal(z['keys'], native.teach.practice())
        assert z['keys'].shape == (648, 6) and z['codes'].shape == (648, 11)
        assert np.isfinite(z['codes']).all()


@pytest.mark.parametrize('bias', [-.55, 0., .55])
def test_prefix(bias):
    limits = np.array(read(native.PILOT)['limits'])
    start = np.array([.45, -1.5, -1.21, 1.36, -.80])
    ready = np.array([0., -1.74, -1.68, 1.53, -.72])
    fresh = [.02, .5, 1., .34, -2., .6]
    other = [.05, .7, 1., -.31, -2., .4]
    x = [None]*8+[fresh]+[other]*6
    tape, target, first, side = prior.move(start, ready, limits, bias, 31, x)
    assert first == 8 and side == 1
    np.testing.assert_allclose(start+tape.sum(0)*limits[0], target)
    assert abs(tape).max() <= .8
    for k in range(len(x)):
        u = prior.move(start, ready, limits, bias, 31, x[:k])[0]
        np.testing.assert_array_equal(u, tape[:31+k])
    v = prior.move(start, ready, limits, bias, 31, x[:8]+[other]*7)[0]
    np.testing.assert_array_equal(tape[:39], v[:39])


@pytest.mark.parametrize('offset', [0., .1, .6])
def test_return_preserves_unseen_revision(offset):
    limits = np.array(read(native.PILOT)['limits'])
    tape = np.zeros((46, 5))
    f = np.array([.2, 1., .4, .2, -3.4, 1.])
    a = policy.rejoin(tape.copy(), np.full(5, offset), f, limits)
    tape[4:10] = .5
    b = policy.rejoin(tape.copy(), np.full(5, offset), f, limits)
    np.testing.assert_array_equal(a[:4], b[:4])
    np.testing.assert_array_equal(b[20:], tape[20:])
    assert abs(b).max() <= .8


def test_earlier_direction_is_diagnostic():
    rows = read(prior.EXTRA)['rows']
    assert len(rows) == 9
    for lag in (0., 1., 2.):
        selected = [r['trials'][f"{.55*np.sign(r['meta']['f'][0])}/{lag}"] for r in rows]
        assert sum(x['grades'][0]['win'] for x in selected) == 8


def test_panel_roles_and_history():
    data = read(panel.OUT)
    assert len(data['rows']) == 113
    observed = set()
    for r in data['rows']:
        m, t = r['meta'], r['details']
        observed.add(m['uid'])
        sign, rev = ('plus', 'minus') if t['guess'] >= 0. else ('minus', 'plus')
        assert r['index'][sign] == r['index']['learned']
        assert r['index'][rev] == r['index']['reverse']
        assert bool(t['use']['learned']) == bool(t['active'] and m['f'][0]*t['guess'] >= 0.)
        n = m['cue']-m['start']
        assert score.get(r, 'learned')['tape'][:n] == score.get(r, 'merge')['tape'][:n]
        assert score.get(r, 'late')['tape'][:n] == score.get(r, 'base')['tape'][:n]
    assert len(observed) == 24
    report = json.loads(score.REPORT.read_bytes())
    assert report['checks'] == sum(len(t['grades']) for r in data['rows'] for t in r['trials'])
    assert report['results']['base']['legal'] == [89, 94, 92]
    for role in ('base', 'learned', 'reverse', 'merge', 'no_elbow', 'neutral', 'receipt', 'late'):
        assert score.results(data['rows'], role) == report['results'][role]


def test_secondary_and_figure():
    from scripts.continual import posture_reserve_direction as mod, posture_reserve_chart as drawing
    output = json.loads(mod.OUT.read_bytes())
    assert digest(mod.PLAN) == mod.LOCK
    assert all(digest(f) == h for f, h in output['pins'].items())
    rows = read(panel.OUT)['rows']
    fitted = panel.Direction(read(native.phase.TRAIN)['games'])
    for role in mod.ROLES:
        assert mod.summarize(rows, fitted, role) == output['roles'][role]
        assert mod.online(rows[:5], fitted, role)[1] == output['roles'][role]['choices'][:5]
    report = json.loads(score.REPORT.read_bytes())
    assert output['roles']['frozen']['legal'] == report['results']['learned']['legal'][0]
    assert drawing.chart(report) == (score.ROOT/'contacts.svg').read_text()
