"""Verify earned spin measurements, feedback chronology and full native reissue."""
from pathlib import Path

import numpy as np

from scripts.experimental import tt1367_spin_audit as audit, tt1368_backspin_probe as probe
from scripts.experimental.tt4_transfer_trial import _hash, _read

study, partner = audit.study, audit.study.S


def test_reactive_law_and_native_receipts():
    cfg = _read(study.PLAN)
    prior = _read(study.G.PLAN)
    assert all(cfg[k] == prior[k] for k in ('deck', 'indices', 'start', 'spin_gate'))
    assert all(_hash(Path(f)) == h for f, h in cfg['pins'].items())
    witness = _read(study.ROOT/'switch.json')
    assert witness['protocol'] == _hash(study.PLAN)
    assert witness['source'] == _hash(study.ROOT/'prior.json')
    assert witness['steps'] == sum(r['steps'] for r in witness['points'])
    assert witness['contacts'] == sum(r['contacts'] for r in witness['points'])
    for p in witness['points']:
        path = study.ROOT/f"prior-{p['i']:02}.json.gz"
        assert _hash(path) == p['source']
        game = _read(path)
        partner.check_game(game)
        for pt in game['points']:
            for q in pt['placements']['requested'][1:]:
                if 'spin_reading' not in q:
                    continue
                prefix = [e for e in pt['events'] if e['time'] <= q['time_s']]
                assert q['spin_reading'] == partner.observed(prefix, q['time_s'])
    history = [[0., 0., 24.], [28., 0., 22.]]
    goal = [.15, -1.34, 1.06, 3.62]
    calls = [partner.direction(dict(reply_seed=k), 2, goal, history) for k in range(256)]
    assert set(calls) == {None, 'side+', 'side-', 'top', 'back'}
    assert calls.count('side-') > calls.count('side+')


def test_post_bounce_counts_and_fallbacks():
    result = _read(audit.ROOT/'summary.json')
    assert all(_hash(Path(f)) == h for f, h in result['pins'].items())
    assert result['matched'] == audit.matched()
    assert len(result['matched']) == 12 and all(r['matched'] for r in result['matched'])
    assert audit.inspect(study.G) == result['prior']
    current = audit.inspect(study)
    assert current == result['current']
    assert audit.gate(current) == result['gate']
    assert not result['passed'] and not result['gate']['backspin']
    assert current['placement']['unsupported'] == 0
    assert current['groups']['special'][1] == 19
    assert current['post']['groups']['side_reversal_10'] == [1, 1]
    assert current['changes']['n'] == current['post']['changes']['n'] == 13


def test_backspin_reissues():
    path = probe.ROOT/'paired.json.gz'
    report = _read(probe.ROOT/'summary.json')
    assert _hash(path) == report['pairs'] and _hash(Path(probe.__file__)) == report['script']
    tape = _read(path)
    assert all(_hash(Path(k)) == h for k, h in tape['pins'].items())
    for label, rows in tape['rows'].items():
        assert probe.summarize(rows) == report['results'][label]
        assert len(rows) == 12
        for r in rows:
            assert r['request']['brush'] == 'back'
            v = r['request']['preview'].get('blade_velocity')
            if v is not None:
                assert np.linalg.norm(v) <= partner.plant.LINEAR_SPEED
    for a, b in zip(tape['rows']['back'], tape['rows']['chop'], strict=True):
        assert (a['id'], a['steps'], a['prefix']) == (b['id'], b['steps'], b['prefix'])
        assert a['request']['target'] == b['request']['target']
