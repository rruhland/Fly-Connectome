from pathlib import Path
from scripts.experimental import tt893_right_coach as C
from scripts.experimental.tt4_transfer_trial import _read, _hash
from scripts.experimental.tt19_view_full_game import digest_json


def test_paired_right_coaching():
    s = _read(C.ROOT/'summary.json')
    p = _read(C.PLAN)
    assert s['protocol'] == _hash(C.PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    rows = list(C.material())
    assert [r['case'] for r in rows] == p['cases']
    assert len({(r['case']['parent'],r['case']['leg']) for r in rows}) == 16
    data = []
    for i,h in enumerate(s['files']):
        f = C.path(i)
        assert _hash(f) == h
        z = _read(f)
        assert z['case'] == p['cases'][i] and z['protocol'] == s['protocol']
        assert z['case']['paid'] == bool(i%2)
        assert z['history'][:15] == rows[i]['history'][:15]
        assert z['replay']['commands'] == digest_json(z['tape'])
        data.append(z)
    assert C.T.stats(data) == s['stats'] == dict(n=16, base=8, teacher=14, save=7, loss=1)
    assert s['advance']


def test_right_course():
    from scripts.experimental import tt894_right_course as H
    p = _read(H.PLAN)
    s = _read(H.ROOT/'summary.json')
    assert s['protocol'] == _hash(H.PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    ids = {v['card']['id'] for v in p['cases']}
    assert len(ids) == 12 and ids.isdisjoint(v['card']['id'] for v in _read(H.R.PLAN)['cases'])
    wins = cues = 0
    for i,h in enumerate(s['files']):
        f = H.ROOT/f'trio-{i:02}.json.gz'
        assert _hash(f) == h
        q = _read(f)['point']
        assert q['card'] == p['cases'][i]['card']
        for w,c in zip(q['windows'],q['credit'],strict=True):
            if H.R.right(w['ticks'][0]['x']):
                wins += c['legal']
                cues += 1
    assert (wins,cues) == (s['paid'],s['right']) == (8,19)
    assert s['coverage']['answered'] == s['total'] == 36 and s['advance']


def test_right_rehearsal():
    from scripts.experimental import tt895_right_rehearsal as K
    s = _read(K.ROOT/'summary.json')
    p = _read(K.PLAN)
    assert s['protocol'] == _hash(K.PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    proof = []
    receipts = []
    for cases in p['jobs']:
        f = K.path(cases[0]['parent'])
        assert _hash(f) == s['files'][f.name]
        z = _read(f)
        assert z['protocol'] == s['protocol']
        for r,c in zip(z['rows'],cases,strict=True):
            assert r['case'] == c and r['replay']['commands'] == digest_json(r['tape'])
            receipts.append([c['paid'],r['replay']['legal']])
        if z['proof']:
            assert digest_json(z['rows'][-1]) == z['proof']
            proof.append(z['proof'])
    assert proof == [s['proof']]
    assert receipts == [r['legal'][:2] for r in s['rows']]
    assert K.W.stats(s['rows']) == s['stats']
    assert s['stats']['legal'] == [8,9,9,8,8,9,8] and not s['advance']
