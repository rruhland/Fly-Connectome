from pathlib import Path
from scripts.experimental import tt906_high_insertion as H, tt908_right_learning as R
from scripts.experimental import tt909_broad_adjustment as B, tt911_left_feedback as L
from scripts.experimental import tt912_wing_extrapolation as X
from scripts.experimental.tt4_transfer_trial import _read,_hash


def result(m):
    p = _read(m.PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    s = _read(m.ROOT/'summary.json')
    assert s['protocol'] == _hash(m.PLAN)
    return p,s


def test_grouped_native_trial():
    p,s = result(H)
    for i,(r,h,a) in enumerate(zip(H.L.material(),s['files'],s['awards'],strict=True)):
        z = _read(H.path(i))
        assert z['case'] == r['case'] == p['cases'][i]
        assert z['protocol'] == s['protocol'] and _hash(H.path(i)) == h
        assert z['prefix'] == r['prefix'] and z['case']['id'] not in z['ids']
        for q,b in zip(z['results'],a,strict=True):
            assert q['replay']['commands'] == H.digest_json(q['tape'])
            assert q['replay']['legal'] == b
    assert H.stats(s['awards']) == s['stats'] == dict(legal=[5,8,2],save=3,loss=0,advance=True)


def test_right_outcome_learning():
    p,s = result(R)
    assert R.training(p['cases']) == p['lessons']
    assert len(p['lessons']) == 95
    with R.context():
        for role,score in zip(R.ROLES,(56,53,58),strict=True):
            a = s['results'][role]
            state = R.M.initial(p,role).state()
            for i,h in enumerate(a['files']):
                f = R.M.path(role,i)
                assert _hash(f) == h
                z = _read(f)
                assert z['start'] == state and z['role'] == role and z['protocol'] == s['protocol']
                assert z['point']['card'] == p['cases'][i]['card']
                assert z['point']['closing_count'] == a['scores'][i]
                state = z['end']
            assert sum(a['scores']) == a['total'] == score
            assert len(state['lessons']) == (95 if role=='locked' else a['right']+95*(role=='carry'))
    assert s['advance'] and not s['online']


def test_wider_partner():
    p,s = result(B)
    t = _read(B.ROOT/'comparison.json')
    assert t['report'] == _hash(B.ROOT/'summary.json')
    changes = []
    for i,h in enumerate(s['files']):
        g,b = _read(B.path(i)),_read(B.B.path(i))
        assert _hash(B.path(i)) == h and g['protocol'] == s['protocol']
        assert B.B.S.match.verify_stream(g,p['deck'],i) == s['stats']['scores'][i]
        v = B.C.A.first(dict(g,index=i),b)
        if v:
            changes.append(v)
    assert changes == t['changes'] and t['net'] == -1 and t['delta'] == -14
    assert s['stats']['median'] == 1 and s['coverage']['answered'] == 29
    assert not t['benefit'] and not s['advance']


def test_left_rehearsal():
    for m,legal in [(L,[30,30,30]),(X,[30,31,26])]:
        _,s = result(m)
        assert L.stats(s['rows']) == s['stats']
        assert s['stats']['agree'] == 42 and s['stats']['legal'] == legal and not s['stats']['advance']
