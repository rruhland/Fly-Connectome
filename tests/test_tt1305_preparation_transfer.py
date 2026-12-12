from pathlib import Path

import numpy as np

from scripts.experimental import tt1305_preparation_transfer as prep


def test_reference_correction_respects_drive_limits_and_gripper():
    baseline = np.array([.7, -.7, .2, 0., -.2, .13])
    result = prep.reference_nudge(baseline, np.zeros(6), np.ones(6), -np.ones(6),
                                 np.ones(6), [2., -2., -.6, .8, .7])
    np.testing.assert_allclose(result, [.8, -.8, -.2, .4, .2, .13], atol=1.e-12)
    tapered = prep.reference_nudge(baseline, np.zeros(6), np.ones(6), -np.ones(6),
                                  np.ones(6), [2., -2., -.6, .8, .7], .25)
    np.testing.assert_allclose(tapered, [.775, -.775, .1, .1, -.1, .13], atol=1.e-12)


def test_all_donors_are_legal_on_disjoint_launches_and_choices_are_reconstructible():
    p = prep._read(prep.PLAN)
    assert all(prep._hash(Path(f)) == h for f, h in p['pins'].items())
    assert len(p['rows']) == 55
    assert len(p['donors']) > 0
    assert {r['launch'] for r in p['donors']}.isdisjoint(r['launch'] for r in p['rows'])
    assert {r['fingerprint'] for r in p['donors']}.isdisjoint(r['fingerprint'] for r in p['rows'])
    for row in p['donors']:
        source = prep.audit.point(row['source'], row['point'])
        assert source['credit'][row['leg']]['legal']
        assert prep.example(row) == row
    for row in p['rows']:
        source = prep.audit.point(row['source'], row['point'])
        w = source['windows'][row['leg']]
        assert row['paid'] == source['credit'][row['leg']]['legal']
        offset = prep.rapid.onset(w, prep.DEPTH_CUE_Y)
        assert row['offset'] == offset
        selected = prep.choice(p['donors'], w['pre'][offset]['x'], p['radius']) if offset else None
        assert row['selected'] == selected


def test_live_arms_keep_incumbent_finish_and_match_native_reissue():
    p = prep._read(prep.PLAN)
    report = prep._read(prep.ROOT/'summary.json')
    assert report['protocol'] == prep._hash(prep.PLAN)
    assert len(report['rows']) == len(p['rows'])
    for row, expected in zip(report['rows'], p['rows'], strict=True):
        assert all(row[k] == v for k, v in expected.items())
        if not row['active']:
            assert set(row['awards'].values()) == {row['paid']}
            continue
        witness = Path(row['witness'])
        data = prep._read(witness)
        assert prep._hash(witness) == row['digest'] and data['case'] == expected
        control = data['trials']['prior']
        assert control['verified']['legal'] == row['paid']
        pt = prep.audit.point(row['source'], row['point'])
        w = pt['windows'][row['leg']]
        assert control['onset'] == w['ticks'][0]
        assert control['tape'] == pt['actions'][control['first']:control['first']+len(control['tape'])]
        for key, trial in data['trials'].items():
            assert trial['verified']['legal'] == row['awards'][key]
            assert trial['verified']['commands'] == prep.digest_json(trial['tape'])
            assert len(trial['history']) == len(trial['tape']) == trial['verified']['ticks']
            for name in ('x', 'q', 'ref', 'incumbent'):
                assert trial['history'][0][name] == control['history'][0][name]
            for obs, u in zip(trial['history'], trial['tape'], strict=True):
                age = obs['age']
                if obs['weight'] == 0:
                    assert u == obs['incumbent']
                else:
                    assert key != 'prior' and (age is None or key == 'bridge' and age < prep.BRIDGE)
                    assert np.max(np.abs(np.subtract(u, obs['incumbent']))) <= prep.RATE + 1.e-12
                    assert u[5] == obs['incumbent'][5]
            assert trial['onset']['x'] == control['onset']['x']
        assert data['trials']['prepare']['tape'][:abs(row['offset'])] == (
            data['trials']['bridge']['tape'][:abs(row['offset'])])
    assert sum(row['active'] for row in report['rows']) == 9
    for role in prep.ROLES:
        assert report['stats']['all']['all'][role] == prep.counts(report['rows'], role)


def test_independent_signed_witness_confirms_every_activated_award():
    report = prep._read(prep.ROOT/'summary.json')
    independent = prep._read(prep.ROOT.parent/'tt1306_preparation_witness/summary.json')
    assert all(prep._hash(Path(f)) == h for f, h in independent['pins'].items())
    active = [r for r in report['rows'] if r['active']]
    assert independent['reissued'] == len(active) * len(prep.ROLES)
    for row, replayed in zip(active, independent['rows'], strict=True):
        for field in ('panel', 'start', 'point', 'leg', 'launch'):
            assert row[field] == replayed[field]
        for role, arm in replayed['arms'].items():
            assert row['awards'][role] == arm['legal']
            if arm['contact'] is not None:
                assert len(arm['contact']) == 3
        for role in prep.ROLES[1:]:
            assert replayed['arms'][role]['onset_reference'] > 0.
