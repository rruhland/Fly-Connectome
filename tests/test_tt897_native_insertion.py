from pathlib import Path
from scripts.experimental import tt897_native_insertion as N, tt898_bilateral_memory as B
from scripts.experimental.tt4_transfer_trial import _read, _hash
from scripts.experimental.tt19_view_full_game import digest_json


def verified(m):
    p = _read(m.PLAN)
    assert all(_hash(Path(f)) == v for f,v in p['pins'].items())
    s = _read(m.ROOT/'summary.json')
    assert s['protocol'] == _hash(m.PLAN)
    return s


def test_nominal_grades():
    q = verified(N.L)
    assert N.V.A.R.stats(q['rows']) == q['stats']
    assert q['both'] and q['advance'] == ['all']
    assert q['stats']['legal'] == [8,10,10,12,10]
    s = verified(B)
    left = [v for v in s['rows'] if v['n'] != 3]
    right = [v for v in s['rows'] if v['n'] == 3]
    assert B.V.A.R.stats(left) == s['left']
    assert B.V.A.R.stats(right) == s['right']
    assert s['left']['legal'] == [85,73,85,73,66]
    assert s['right']['legal'] == [8,8,12,12,10]
    assert not s['advance']


def test_matched_insertion():
    s = verified(N)
    for group in _read(N.PLAN)['jobs']:
        f = N.ROOT/N.B.path(group[0]['parent']).name
        assert s['files'][f.name] == _hash(f)
        z = _read(f)
        assert z['protocol'] == s['protocol']
        for trial, c in zip(z['rows'],group,strict=True):
            assert trial['case'] == c and trial['legal'][0] == c['paid']
            assert len(trial['records']) == 5
            for arm,y in zip(trial['records'],trial['legal'],strict=True):
                assert arm['replay']['commands'] == digest_json(arm['tape'])
                assert arm['replay']['legal'] == y
    assert N.W.stats(s['rows']) == s['stats']
    assert s['stats']['legal'] == [6,10,9,11,10]
    assert s['both'] and s['advance']


def test_live_right_transfer():
    from scripts.experimental import tt899_right_generalization as G
    s = verified(G)
    p = _read(G.PLAN)
    for role,total,paid in zip(G.ROLES,(30,50,34),(9,17,11),strict=True):
        r = s['results'][role]
        state = p['start']
        for i,h in enumerate(r['files']):
            f = G.path(role,i)
            assert _hash(f) == h
            z = _read(f)
            assert z['protocol'] == s['protocol'] and z['variant'] == role and z['start'] == state
            assert p['cases'][i]['card'] == z['point']['card']
            assert z['point']['closing_count'] == r['scores'][i]
            state = z['end']
        assert sum(r['scores']) == r['total'] == total and r['paid'] == paid
    assert s['results']['paired']['coverage']['answered'] == 50 and s['advance']
