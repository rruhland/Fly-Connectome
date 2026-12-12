from pathlib import Path
import numpy as np
import pytest
from scripts.experimental import tt1150_shared_player as shared
from scripts.experimental import tt1147_geared_pairs as pairs
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_pins_and_raw_switches():
    for m in (shared, pairs, pairs.L, pairs.L.K, shared.U, shared.U.S):
        p = _read(m.PLAN)
        assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    for view in _read(shared.PLAN)['views']:
        z = _read(shared.ROOT/f'{view}.json.gz')
        path = shared.ROOT/f'{view}-memory.json.gz'
        before = _read(shared.U.ROOT/f'{view}-geared-0.json.gz')
        assert z['protocol'] == _hash(shared.PLAN) and z['memory'] == _hash(path)
        assert z['control'] == z['revisit']
        assert z['bounce']['rgb'] == before['trial']['rgb_sha256']
        assert z['bounce']['controls'] == before['trial']['ticks']
        assert z['bounce']['updates'] > 0
        assert _read(path)['bounce'] == before['after']


def test_boundaries_and_frozen_comparison():
    limits = (np.ones(6), -np.ones(6), np.ones(6))
    m = shared.api.CameraPlayer(None, limits, shared.W.CENTER, shared.W.RISE)
    with pytest.raises(RuntimeError):
        m.step(None, None, None)
    with pytest.raises(ValueError):
        m.begin('unknown')
    m.begin('table')
    m.on_return(-1)
    with pytest.raises(RuntimeError):
        m.begin('bounce')
    m.on_arm_failure()
    m.begin('bounce')
    with pytest.raises(RuntimeError):
        m.on_return(1)
    with pytest.raises(ValueError):
        m.step({'left': None}, None, None)
    altered = m.checkpoint()
    altered['prior'] = []
    with pytest.raises(ValueError):
        shared.api.CameraPlayer(None, limits, shared.W.CENTER, shared.W.RISE, checkpoint=altered)


def test_independent_reissues_and_no_reuse():
    assert not set(_read(pairs.PLAN)['seeds']).intersection(
        _read(pairs.L.PLAN)['seeds'].values())
    for m in (pairs.L, pairs, shared.U):
        s = _read(m.ROOT/'summary.json')
        assert s['protocol'] == _hash(m.PLAN)
        assert len(s['rows']) == {pairs.L:6, pairs:8, shared.U:8}[m]
        for r in s['rows']:
            name = ('{arm}-{i}' if m is pairs else
                    '{arm}-{profile}' if m is pairs.L else '{view}-{profile}-{i}')
            f = m.ROOT/(name.format(**r)+'.json.gz')
            proof = m.ROOT/('audit-'+f.name)
            z, a = _read(f), _read(proof)
            assert r['audit'] == _hash(proof)
            assert r['source'] == a['source'] == _hash(f)
            assert a['trace'] == z['trial']['motor']['goals_and_force_sha256']
            assert len(a['verified']) == r['score'] and r['gap'] > 0
            if r.get('arm') == 'frozen':
                assert z['before'] == z['after']
