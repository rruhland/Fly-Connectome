from pathlib import Path
from scripts.experimental import tt900_high_exposure as H, tt901_right_retention as C
from scripts.experimental import tt902_high_coach as Z, tt903_release_audit as R
from scripts.experimental.tt4_transfer_trial import _read,_hash


def check(m):
    p = _read(m.PLAN)
    assert all(_hash(Path(f)) == v for f,v in p['pins'].items())
    s = _read(m.ROOT/'summary.json')
    assert s['protocol'] == _hash(m.PLAN)
    return p,s


def test_high_exposure():
    p,t = check(H)
    r = _read(H.ROOT/'result.json')
    s = _read(H.ROOT/'native-audit.json')
    assert r['play'] == _hash(H.ROOT/'summary.json')
    assert r['audit'] == _hash(H.ROOT/'native-audit.json')
    assert s['completed'] == t['completed'] == 5
    assert s['replies'] == s['paid'] == 12 and not s['penetration']
    assert len(s['high_patch']) == r['earned_high'] == 4 and r['advance']
    assert sum(a['legal'] for a in s['high_patch']) == 1
    assert all(_hash(Path(f)) == h for f,h in s['files'].items())
    state = p['start']
    for i,h in enumerate(t['files']):
        z = _read(H.path(i))
        assert _hash(H.path(i)) == h == _read(H.ROOT/f'replay-{i:02}.json.gz')['pins']['source']
        assert state == z['start'] and z['point']['card'] == p['cases'][i]['card']
        state = z['end']


def test_prior_retention():
    _,s = check(C)
    for j,name in enumerate(('ordinary','practice')):
        rows = [r for r in s['rows'] if r['n']//2 == j]
        assert C.stats(rows) == s[name] and len(rows) == (74,34)[j]
    assert not s['advance']


def teacher(m):
    p,s = check(m)
    cases = list(m.material())
    assert p['cases'] == [v['case'] for v in cases]
    records = []
    for i,(r,h) in enumerate(zip(cases,s['files'],strict=True)):
        z = _read(m.path(i))
        assert _hash(m.path(i)) == h and z['protocol'] == s['protocol']
        assert z['case'] == r['case'] and z['history'][:15] == r['history'][z['onset']-r['onset']:][:15]
        assert z['replay']['commands'] == Z.digest_json(z['tape'])
        if m is not Z:
            assert z['prefix'] == r['prefix']
        records.append(z)
    assert Z.T.stats(records) == s['stats']
    return s


def test_high_coach():
    s = teacher(Z)
    assert s['stats'] == dict(n=6,base=2,teacher=6,save=4,loss=0)
    assert s['advance'] and s['starts'] == 4


def test_unlogged_slow_adjustments():
    z = _read(R.ROOT/'audit-18.json')
    assert all(_hash(Path(f)) == v for f,v in z['pins'].items())
    q = z['results']
    assert q['practice']['recorded'] + q['practice']['changed'] == 45
    game = [v for v in q['fresh']['rows'] if v['i']==2]
    assert len(game) == 1
    a = game[0]
    assert a['ordinary'] == 8 and [c['leg'] for c in a['extra'] if c['change']] == [50,232]
    g = _read(R.C.ROOT/'carry-02.json.gz')
    m = R.Q.Motor(_read(R.C.PLAN)['rule'])
    assert dict(i=2,j=0,**R.inspect(m,g['points'][0])) == a


def test_delayed_high_coach():
    from scripts.experimental import tt904_late_coach as L
    s = teacher(L)
    assert s['stats'] == dict(n=11,base=5,teacher=9,save=4,loss=0)
    assert s['advance'] and s['starts'] == 4
