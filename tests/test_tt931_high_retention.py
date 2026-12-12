from pathlib import Path
from scripts.experimental import tt931_high_retention as L,tt932_learning_history as K,tt933_label_actions as H
from scripts.experimental.tt4_transfer_trial import _read,_hash


def checked(m):
    p = _read(m.PLAN)
    s = _read(m.ROOT/'summary.json')
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    assert s['protocol'] == _hash(m.PLAN)
    return p,s


def test_all_receipts():
    p,s = checked(L)
    rows = []
    for job,h in zip(p['jobs'],s['files'],strict=True):
        f = L.path(job['i'])
        z = _read(f)
        assert _hash(f) == h and z['protocol'] == s['protocol']
        assert z['job'] == job and job['id'] not in z['ids']
        for r,c in zip(z['rows'],job['cases'],strict=True):
            assert r['case'] == c
            for v in r['records']:
                assert v['replay']['commands'] == L.digest_json(v['tape'])
            rows.append(dict(i=job['i'],**c,legal=[v['replay']['legal'] for v in r['records']]))
    assert s['rows'] == rows and len(rows) == 40
    assert [sum(r['legal'][j] for r in rows) for j in range(4)] == [32,26,19,26]
    assert sum(r['paid'] and not r['legal'][0] for r in rows) == 1
    assert sum(not r['paid'] and r['legal'][0] for r in rows) == 8
    assert s['stats']['advance'] and s['stats']['prior']


def test_timing_attribution():
    p,s = checked(K)
    assert s['states'][-2]['labels'] == [196,7237] and s['states'][-1]['labels'] == [220,8742]
    assert len(s['rows']) == 1529
    for k,v in s['stats'].items():
        assert sum(r['modes'][k]!=r['modes']['carry'] for r in s['rows']) == v['changed']
    _,q = checked(H)
    assert len(q['rows']) == len(s['changes']) == 5
    for r,c in zip(q['rows'],s['changes'],strict=True):
        assert r['change'] == c and c['matched']
        for v in r['records'].values():
            assert v['branch'] in (0,1)
            assert v['first_difference'][v['branch']] is None
            assert v['first_difference'][1-v['branch']] == c['offset']
            assert v['paid'] == c['legal'][v['branch']]
    assert q['both'] and q['lost']['positive'] == [19] and q['lost']['negative'] == [7,13]
