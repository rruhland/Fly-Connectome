from pathlib import Path
from scripts.experimental import tt934_early_games as Y, tt934_report as R, tt935_mixed_transfer as A
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_enrollment_and_coverage():
    p = _read(Y.PLAN)
    s = _read(Y.ROOT/'summary.json')
    assert s['protocol'] == _hash(Y.PLAN) and s['auditor'] == _hash(Path(R.__file__))
    for m in (Y,A):
        assert all(_hash(Path(f)) == v for f,v in _read(m.PLAN)['pins'].items())
    assert s['net'] == 3 and s['lost'] == 0 and not s['transfer'] and not s['advance']
    assert [r['i'] for r in s['indirect']] == [22]
    assert all(c['matched'] for c in s['changes'])
    assert sum(c['offset']==6 for c in s['changes']) == 9
    with Y.context():
        for name,n,hi,won,replies in [('paired',62,8,2,62),('early',71,9,6,70)]:
            f = Y.ROOT/f'{name}.json'
            assert _hash(f) == s['reports'][name]
            r = _read(f)
            z = _read(A.ROOT/f'{name}.json')
            assert z['protocol'] == _hash(A.PLAN)
            assert all(_hash(Path(k)) == h for k,h in z['files'].items())
            assert z['stats']['nearest'] > .0148 and z['stats']['replies'] == replies
            assert z['stats']['high'] == hi and z['stats']['high_paid'] == won
            assert sum(row['legal'] for row in z['rows']) == n
            assert r['stats']['total'] == n
            state = p['start']
            for i,h in zip(Y.INDICES,r['files'],strict=True):
                path = Y.G.path(name,i)
                a = _read(path)
                assert _hash(path) == h and a['start'] == state and a['protocol'] == _hash(Y.PLAN)
                Y.G.check_families(a)
                assert a['returns'] == Y.G.S.match.verify_stream(a,p['deck'],i)
                assert a['points'][-1]['reason'] == 'arm_fault'
                for j,pt in enumerate(a['points']):
                    replay = _read(A.path(name,i,j))
                    assert replay['source'] == h and replay['native']['clearance']['clear']
                    if name=='early':
                        for w,c in zip(pt['windows'],pt['credit'],strict=True):
                            e = c['eligibility']
                            assert bool(e.get('early')) == (Y.F.Z.aperture(w)>=1.25)
                state = a['end']
            if name=='early':
                assert z['stats']['high_early'] == hi and z['stats']['early_paid'] == 9


def test_lateral_choices():
    from scripts.experimental import tt936_point_scope as V
    R = V.R
    s = _read(R.ROOT/'summary.json')
    assert s['protocol'] == _hash(R.PLAN) and s['scope'] == _hash(V.PLAN)
    for m in (R,V):
        assert all(_hash(Path(f)) == h for f,h in _read(m.PLAN)['pins'].items())
    rows = []
    for job,h in zip(_read(R.PLAN)['jobs'],s['files'],strict=True):
        f = R.path(job['i'],job['j'])
        g = _read(f)
        assert g['protocol'] == s['protocol'] and _hash(f) == h and g['job'] == job
        for q,c in zip(g['rows'],job['cases'],strict=True):
            assert c == q['case']
            for r in q['records']:
                assert r['replay']['commands'] == R.digest_json(r['tape'])
            rows.append(dict(c,legal=[r['replay']['legal'] for r in q['records']],
                matched=all(r['arrival']==c['arrival'] for r in q['records'])))
    assert rows == s['rows'] and len(rows) == 21
    matched = [r for r in rows if r['matched']]
    assert len(matched) == 20 and sum(any(r['legal']) for r in matched) == 16
    assert sum(r['paid'] for r in matched) == 14 and not s['advance']
