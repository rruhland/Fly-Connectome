from pathlib import Path
import pytest
from scripts.experimental import tt919_combined_skills as G, tt920_left_authority as B, tt921_mixed_receipts as A
from scripts.experimental.tt4_transfer_trial import _read,_hash


def checked(m):
    p = _read(m.PLAN)
    assert all(_hash(Path(f)) == v for f,v in p['pins'].items())
    s = _read(m.ROOT/'summary.json')
    assert s['protocol'] == _hash(m.PLAN)
    return p,s


def test_mixed():
    p,s = checked(G)
    assert not s['advance'] and not s['transfer']
    assert len(s['changes']) == 7 and all(r['matched'] for r in s['changes'])
    for role,total in [('prior',52),('combined',55)]:
        f = G.ROOT/f'{role}.json'
        assert s['reports'][role] == _hash(f)
        report = _read(f)
        state = p['start']
        scores = []
        for i,h in zip(G.INDICES,report['files'],strict=True):
            f = G.path(role,i)
            g = _read(f)
            assert h == _hash(f) and g['protocol'] == s['protocol']
            assert g['start'] == state and g['points'][-1]['reason'] == 'arm_fault'
            G.check_families(g)
            state = g['end']
            scores.append(G.S.match.verify_stream(g,p['deck'],i))
        assert G.E.X.M.stats(scores) == report['stats']
        assert sum(scores) == total and report['stats']['median'] == 3
    for r in s['changes']:
        if r['legal'] == [True,False]:
            g = _read(G.path('combined',r['i']))
            assert g['points'][r['j']]['credit'][r['k']]['eligibility']['right']['use']
    assert s['net'] == 3 and s['lost'] == 0
    invalid = _read(G.ROOT.parent/'tt917_combined_skills/combined-12.json.gz')
    with pytest.raises(AssertionError):
        G.check_families(invalid)


def test_receipts():
    p,s = checked(A)
    assert all(_hash(Path(f)) == h for f,h in s['files'].items())
    assert len(s['rows']) == 67 and s['stats']['replies'] == s['stats']['paid'] == 55
    assert s['stats']['nearest'] > .015
    fired = []
    for r in s['rows']:
        if not r['high']:
            continue
        pt = _read(G.path('combined',r['i']))['points'][r['j']]
        k = r['leg']
        assert not r['legal'] and G.H.U.L.high(pt['windows'][k]['ticks'][10]['x'])
        e = pt['credit'][k]['eligibility']
        assert e.get('high') or e['route']['use']
        fired.append(bool(e.get('high')))
    assert len(fired) == 4 and sum(fired) == 3


def test_actual_drives():
    p,s = checked(B)
    z = _read(B.ROOT/'depth.json')
    assert z['protocol'] == s['protocol']
    assert z['stats'] == B.B.stats([r for r in z['rows'] if r['n']>=2])
    assert not s['advance'] and not z['stats']['advance']
    for j,key in enumerate(['earlier','later']):
        assert s[key] == B.stats([r for r in s['rows'] if r['n']//2 == j])
    m = B.Q.E.motor('carry')
    count = 0
    for r,w in B.B.samples(p['groups']):
        f = p['groups'][r['n']][r['i']]
        g = _read(Path(f))
        pt = g.get('points',[g.get('point')])[r['j']]
        d,body = B.drives(m,w,r['wing'])
        action = m.actor.act('optical',d[0],*body,m.limits)
        assert action.tolist() == pt['actions'][w['t']+10]
        count += 1
    assert count == 153


def test_mixed_coach():
    from scripts.experimental import tt922_mixed_coach as C
    p,s = checked(C)
    records = []
    for i,(r,h) in enumerate(zip(C.samples(),s['files'],strict=True)):
        f = C.path(i)
        z = _read(f)
        assert _hash(f) == h and z['protocol'] == s['protocol']
        assert z['case'] == r['case'] == p['cases'][i]
        assert z['history'][:15] == r['history'][:15]
        assert z['replay']['commands'] == C.digest_json(z['tape'])
        records.append(z)
    assert s['advance'] and s['stats'] == C.L.T.stats(records)
    assert s['high'] == 4 and s['low'] == 0


def test_high_reuse():
    from scripts.experimental import tt923_high_reuse as V
    p,s = checked(V)
    cases = [r['case'] for r in V.samples()]
    assert cases == p['cases']
    assert not s['advance'] and s['save'] == 1
    assert [r['index'] for r in s['rows']] == [i for i,c in enumerate(cases) if not c['paid']]
    for r in s['rows']:
        f = V.path(r['index'])
        g = _read(f)
        assert _hash(f) == r['source'] and g['protocol'] == s['protocol']
        assert g['case']['id'] not in g['ids'] and len(g['ids']) == 4
        x = g['result']
        assert x['replay']['legal'] == r['legal']
        assert x['replay']['commands'] == V.digest_json(x['tape'])


def test_omitted_launch():
    from scripts.experimental import tt924_protected_cues as K
    p,s = checked(K)
    rows = list(K.samples(p))
    assert K.test(rows) == s['stats'] and rows == s['rows']
    assert s['stats']['protected'] == 377
    assert all(not v['advance'] for v in s['stats']['groups'].values())
    for r in rows:
        if 'donor' in r:
            assert rows[r['donor']]['id'] != r['id']
