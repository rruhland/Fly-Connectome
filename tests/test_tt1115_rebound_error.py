"""Sparse delayed measurements support a fractional tick and a local update."""
from pathlib import Path

import numpy as np

from scripts.experimental import tt1116_rebound_history as H
from scripts.experimental.tt4_transfer_trial import _hash, _read

R = H.R


def optical_arc(ticks, velocity, contact=11.25, gravity=10.):
    t = (np.array(ticks) - contact)[:, None] / 60
    pos = H.W.CENTER + [0., 0., .026] + velocity * t - [0., 0., gravity / 2] * t**2
    return np.column_stack([ticks, pos]).tolist()


def test_fractional_optical_intersection():
    v = np.array([.05, -.05, -1.6])
    w = np.array([.05, -.11, 1.4])
    falling = optical_arc([0, 2, 4, 8, 10], v)
    rising = optical_arc([14, 16, 18, 20], w)
    t, before, after = R.intersection(falling, rising, 10.)
    np.testing.assert_allclose(t, 11.25, atol=1e-12)
    np.testing.assert_allclose(before, v, atol=1e-12)
    np.testing.assert_allclose(after, w, atol=1e-12)
    assert R.intersection(falling, optical_arc([14, 16, 18, 20], v), 10.) is None
    assert R.intersection(falling, optical_arc([14, 16, 18, 20], w, 24.), 10.) is None


def test_frozen_and_online():
    limits = tuple(np.full(6, val) for val in [.08, -1.8, 1.8])
    for role in ['carry', 'frozen']:
        m = R.Rebound(limits, H.W.CENTER, H.W.RISE, role)
        m.g = 10.
        state = m.state()
        m.h = optical_arc([14, 16, 18, 20], np.array([0., -.06, 1.4]))
        incoming = optical_arc([2, 4, 6, 8, 10], np.array([0., 0., -1.6]))
        m.approach = incoming, (11.25/60, H.W.CENTER[:2], np.zeros(2), 1.6, 1.6)
        m.adapt()
        assert len(m.hits) == 1 and m.approach is None
        if role == 'carry':
            np.testing.assert_allclose(m.bias, [0., .005], atol=1e-12)
            assert m.e < state['e'] and m.trials == 1
        else:
            assert m.state() == state


def test_historical_only():
    p = _read(H.PLAN)
    assert p['seeds'] == _read(H.A.PLAN)['seeds'] + _read(H.S.PLAN)['seeds']
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    summary = _read(H.ROOT / 'summary.json')
    assert summary['protocol'] == _hash(H.PLAN)
    rows = summary['rows']
    assert {(r['i'], r['profile']) for r in rows if r['role'] == 'carry'} == {
        (i, profile) for i in range(7) for profile in p['profiles']}
    for r in rows:
        path = Path(r['path'])
        receipt = path.parent / ('audit-' + path.name)
        assert r['digest'] == _hash(path) == _read(receipt)['digest']
        assert r['audit'] == _hash(receipt)
        assert r['score'] == len(_read(receipt)['verified']) and r['gap'] > 0
        z = _read(path)
        assert not z['before']['trials'] and z['before']['bias'] == [0., 0.]
        assert z['trial']['seed'] == p['seeds'][r['i']]
        assert z['censored'] == r['survived']
        assert all(x is None or (j - t == 2 and t % 2 == 0)
                   for j, (t, x, *_) in enumerate(z['history']))


def test_response_checks():
    from scripts.experimental import tt1117_rebound_checks as J

    summary = _read(J.ROOT / 'summary.json')
    assert summary['source'] == _hash(H.ROOT / 'summary.json')
    assert summary['protocol'] == _hash(J.PLAN)
    assert all(_hash(Path(f)) == h for f, h in _read(J.PLAN)['pins'].items())
    assert len(summary['rows']) == 14
    for row in summary['rows']:
        path, _ = H.paths(row['profile'], 'carry', row['i'])
        assert row['digest'] == _hash(path)
        assert J.errors(_read(path)) == row['errors']
    assert sum('strict' in row for row in summary['rows']) == 8


def test_strict_pairs():
    from scripts.experimental import tt1118_strict_pairs as P

    summary = _read(P.ROOT / 'summary.json')
    assert summary['protocol'] == _hash(P.PLAN)
    assert all(_hash(Path(f)) == h for f, h in _read(P.PLAN)['pins'].items())
    rows = summary['rows']
    assert len(rows) == 14
    for r in rows:
        path = Path(r['path'])
        audit = path.parent / ('audit-' + path.name)
        assert _hash(path) == r['digest'] == _read(audit)['digest']
        assert _hash(audit) == r['audit'] and r['gap'] > 0
        assert _read(path)['before'] == _read(path)['after']
        carry, _ = H.paths(r['profile'], 'carry', r['i'])
        assert _hash(carry) == r['paired']
        assert _read(carry)['trial']['seed'] == _read(path)['trial']['seed']
    a = summary['comparison']
    assert a['wins'] - a['losses'] == a['carry'] - a['frozen']
