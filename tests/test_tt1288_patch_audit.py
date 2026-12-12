"""Regress pre-impact evidence and actual contact separately on TT1286."""
from pathlib import Path

from scripts.experimental import tt1288_patch_audit as study
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_evidence_and_report():
    path = study.ROOT/'witnesses.json.gz'
    tape = _read(path)
    report = _read(study.ROOT/'summary.json')
    assert _hash(path) == report.pop('witnesses')
    assert _hash(Path(study.__file__)) == report.pop('script')
    assert all(_hash(Path(k)) == v for k, v in tape['pins'].items())
    assert study.summary(tape['rows']) == report
    assert len(tape['unearned']) == 9
    assert sum(r['family'] == 'low' for r in tape['unearned']) == 4
    for r in tape['rows']:
        assert all(p['state'][0] <= r['last_sample_s'] < r['stop_s'] for p in r['all_proofs'])
        assert set(r['census']) <= set(r['expanded'])
        assert r['matched'] == any(study.identity(p) == study.identity(r['predicted'])
                                   for p in r['all_proofs'])


def test_earlier_low_crossings_survive_later_touch():
    rows = _read(study.ROOT/'witnesses.json.gz')['rows']
    actual = {(r['launch'], r['leg']):r for r in rows if 'low_95' in r['timed']}
    assert set(actual) == {(5717, 2), (5717, 5), (4360, 1)}
    assert all(r['matched'] and r['touch'][2] > .95 and r['position_error_m'] < .00005
               for r in actual.values())
    assert sum('low_95' in r['census'] for r in actual.values()) == 1
    assert sum(r['paid'] for r in actual.values()) == 1
    # Two source atlases may describe the same timed crossing.
    assert {p['atlas'] for p in actual[5717, 2]['all_proofs'] if p['state'][3] < .95} == {'TT273', 'TT261'}
    for slot in (4, 8):
        game = _read(study.audit.pilot.ROOT/f'prior-{slot:02}.json.gz')
        inputs, _, _ = study.census.record_game(game, slot)
        for e, (path, _, _) in zip(inputs, study.flight.paths(inputs), strict=True):
            ref = actual.get((e['launch'], e['leg']))
            if ref:
                assert list(study.all_patches(path)) == ref['all_proofs']


def test_deep_previews_cut_off_by_arm():
    rows = _read(study.ROOT/'witnesses.json.gz')['rows']
    planned = [r for r in rows if r['family'] == 'deep']
    assert len(planned) == 3
    for r in planned:
        assert r['extreme'] and r['stop_after_preview_s'] < 0
        assert 'at_preview_time' not in r and not r['matched']
        assert r['touch'][1] > -1.60 and 'deep' not in r['expanded']
    deep, = [r for r in rows if 'deep' in r['contacts']]
    assert (deep['launch'], deep['leg'], deep['family'], deep['paid']) == (6801, 3, 'high', True)
