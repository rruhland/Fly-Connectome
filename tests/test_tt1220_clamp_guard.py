"""Check native guard detection, exact matched response, and untouched controls."""
from contextlib import closing
from pathlib import Path

import numpy as np

from scripts.experimental import tt1220_clamp_guard as guard, tt1221_clamp_audit as audit
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_obstruction_timing():
    landing = dict(time=2.)
    separation = dict(time=2.01)
    for t, expected in ((1.99, 'before_landing'), (2., 'simultaneous_landing'),
                        (2.005, 'before_table_separation'), (2.1, 'without_prior_patch')):
        assert audit.classify(landing, separation, dict(time=t), None) == expected
    assert audit.classify(landing, separation, dict(time=2.1), True) == 'after_timed_patch'


def test_live_footprint_and_matched_control():
    raw = audit.ROOT/'observations.json.gz'
    data = _read(raw)
    summary = _read(audit.ROOT/'summary.json')
    assert _hash(raw) == summary['tape']
    assert all(_hash(Path(k)) == h for k, h in data['files'].items())
    assert audit.summarize(data['live']) == summary['live']
    cut, = [r for r in data['live'] if r['clipped']]
    assert cut['launch'] == 8349 and cut['earned'] and not cut['retained_knots']
    assert cut['timing'] == 'simultaneous_landing' and cut['actual_patch'] is None
    after, = [r for r in data['live'] if r['timing'] == 'after_timed_patch']
    assert after['fixture']['collider'] == 'tt29_camera_foot' and not after['clipped']
    assert all(not r['clipped'] for r in data['historical'])
    matched = data['matched']
    assert matched['rejected']['velocity'] == matched['predicted']['predicted_departure']
    assert matched['alternative']['contact']['side'] == 1
    assert not any(e['kind'] == 'fixture_contact' for e in matched['alternative']['events'])
    assert len(data['protected']) == 5


def test_actual_terminal_departure_on_stationary_clamp():
    case = _read(Path('artifacts/tt1203_fresh_switch/prior-04.json.gz'))['points'][1]
    sep = [e for e in case['events'] if e['kind'] == 'separation' and e['collider'] == 'rival_racket'][-1]
    fixture, = [e for e in case['events'] if e['kind'] == 'fixture_contact']
    with closing(audit.switch.reach.arena()) as a:
        original = a.partner.flight._window
        with guard.enabled(a) as detector:
            result = audit.check_departure(detector, sep)
            assert result['native_knots'] > 0 and result['retained_knots'] == 0
            hit = result['collision']
            assert hit['collider'] == fixture['collider']
            assert abs(hit['time'] + sep['time'] - fixture['time']) < 1e-8
            np.testing.assert_allclose(hit['location'], fixture['location'], atol=1e-8, rtol=0.)
            assert len(detector.fixed) == 13
        assert a.partner.flight._window == original
