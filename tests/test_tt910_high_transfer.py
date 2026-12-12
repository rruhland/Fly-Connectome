from pathlib import Path
from scripts.experimental import tt910_high_transfer as H
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_high_transfer():
    p = _read(H.PLAN)
    assert all(_hash(Path(f)) == v for f,v in p['pins'].items())
    assert {c['card']['id'] for c in p['cases']}.isdisjoint(c['id'] for c in _read(H.U.PLAN)['cases'])
    s = _read(H.ROOT/'summary.json')
    assert s['protocol'] == _hash(H.PLAN)
    for name,n,hi,touches in [('base',17,2,0),('paired',40,12,6)]:
        root = H.ROOT/name
        a = s['results'][name]
        b = _read(root/'summary.json')
        z = _read(root/'native-audit.json')
        assert a['audit'] == _hash(root/'native-audit.json') and a['report'] == _hash(root/'summary.json')
        assert all(_hash(Path(f)) == v for f,v in z['files'].items())
        assert a['paid'] == z['paid'] == z['replies'] == a['replies'] == n
        assert a['high_wins'] == sum(r['legal'] for r in z['high_patch'] if r['leg']) == hi
        assert b['practice']['actual']['high']['legal'] == touches
        assert not z['penetration'] and z['completed'] == 8
        state = p['start']
        for i,h in enumerate(b['files']):
            f = H.path(name,i)
            assert _hash(f) == h == _read(root/f'replay-{i:02}.json.gz')['pins']['source']
            r = _read(f)
            assert state == r['start'] and r['protocol'] == s['protocol']
            assert r['point']['card'] == p['cases'][i]['card']
            state = r['end']
    assert s['advance'] and s['net'] == 2
    assert len(s['changes']) == 8 and all(r['offset']==10 and r['matched'] for r in s['changes'])


def test_high_errors():
    from scripts.experimental import tt913_high_errors as X, tt914_early_recovery as A
    for m,wins in [(X,[4293]),(A,[3191,14648,15773])]:
        p = _read(m.PLAN)
        assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
        s = _read(m.ROOT/'summary.json')
        assert s['protocol'] == _hash(m.PLAN)
        records = []
        for i,(r,h) in enumerate(zip(X.samples(),s['files'],strict=True)):
            z = _read(m.path(i))
            assert _hash(m.path(i)) == h and z['protocol'] == s['protocol']
            assert z['case'] == r['case'] == p['cases'][i]
            assert z['replay']['commands'] == X.digest_json(z['tape'])
            records.append(z)
        assert X.L.T.stats(records) == s['stats']
        assert s['starts'] == wins and not s['advance']


def test_rehearsal_control():
    from scripts.experimental import tt915_high_rehearsal as B, tt916_contact_objective as C
    for m in (B,C):
        p = _read(m.PLAN)
        assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
        s = _read(m.ROOT/'summary.json')
        assert s['protocol'] == _hash(m.PLAN) and not s['advance']
    a = _read(B.ROOT/'summary.json')
    assert a['correct'] == [11,7] and sum(r['checked'] for r in a['rows']) == 380
    assert len(s['rows']) == 7 and s['saves'] == [0,0]
    for r in s['rows']:
        assert a['rows'][r['n']]['repair'] == r['variants'][0]['repair']
    for j,hits in enumerate(s['hits']):
        assert hits == [sum(r['variants'][j]['rounds'][i]['hits'] for r in s['rows']) for i in range(3)]
    assert s['hits'] == [[92,93,67],[92,123,127]]
