from pathlib import Path
from unittest.mock import patch
import numpy as np
from scripts.experimental import tt886_intervention_credit as K, tt888_direct_credit as M
from scripts.experimental.tt4_transfer_trial import _read, _hash


def evidence(root):
    plan = root/'protocol.json'
    p = _read(plan)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    s = _read(root/'summary.json')
    assert s['protocol'] == _hash(plan)
    with patch.multiple(K, ROOT=root, PLAN=plan):
        files, records, rows = K.read(p)
    assert files == s['files']
    for z in records:
        assert z['source']['legs'] == [r['leg'] for r in z['rows']]
    for r in rows:
        assert max(r['margins']) >= -1.
        assert r['role'] == np.argmax(r['margins'])+1
        assert len(r['results']) == 4 and all(b['replayed'] for b in r['results'])
    return s, records, rows


def test_matched_held_commands():
    s, _, rows = evidence(K.ROOT)
    scores, seq = K.fit(rows)
    assert scores.tolist() == s['scores']
    assert s['rule'] == [K.select(row,i) for i,row in enumerate(scores)] == [0,1,2,3]
    assert len(rows) == s['n'] == 50
    for role, choices in [('sequential', seq), ('fitted', [s['rule'][r['role']] for r in rows])]:
        pairs = [(r['results'][0]['legal'],r['results'][i]['legal']) for r,i in zip(rows,choices,strict=True)]
        index = s['roles'].index(role)
        assert s['saved'][index] == pairs.count((False,True))
        assert s['lost'][index] == pairs.count((True,False))
    assert s['saved'][-2] == 5 and not s['lost'][-2]
    assert sum(not r['results'][0]['legal'] and r['first'] and r['results'][r['role']]['legal']
               for r in rows) == 2


def test_direct_activation():
    assert all(_hash(Path(f)) == h for f,h in _read(M.PLAN)['pins'].items())
    s = _read(M.ROOT/'summary.json')
    assert s['protocol'] == _hash(M.PLAN)
    assert s['counts'] == [427,4,5,41]


def test_earlier_credit_transfers():
    from scripts.experimental import tt887_credit_transfer as B
    s, records, rows = evidence(B.ROOT)
    trials, stats, scores = B.compare(records)
    assert len(trials) == len(rows) == 59
    assert (trials, stats, scores) == (s['trials'], s['stats'], s['scores'])
    assert stats['carry']['saved'] == s['oracle'] == 6 and stats['carry']['lost'] == 1
    assert stats['carry']['early'] > stats['cold']['early']
    assert stats['carry']['advance'] and stats['carry'] == stats['locked']
    assert not s['learning']


def test_extended_screen():
    from scripts.experimental import tt891_credit_reach as Z
    assert all(_hash(Path(f)) == h for f,h in _read(Z.PLAN)['pins'].items())
    s = _read(Z.ROOT/'exposure.json')
    assert s['protocol'] == _hash(Z.PLAN) and not s['advance']
    assert sum(not r['legal'] for r in s['rows']) == s['exposed'] == 4
    assert sum(r['first'] and r['legal'] for r in s['rows']) == s['opening'] == 2
