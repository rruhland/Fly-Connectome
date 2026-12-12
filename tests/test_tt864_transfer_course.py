from pathlib import Path
from scripts.experimental import tt864_transfer_course as T, tt864_audit as A
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_disjoint_left_practice():
    p = _read(T.PLAN)
    assert not {v['card']['id'] for v in p['cases']}&{v['card']['id'] for v in _read(T.U.PLAN)['cases']}
    assert p['start']['n']==[148,4686] and len(p['lessons'])==164
    s = _read(T.ROOT/'summary.json')
    a = _read(T.ROOT/'audit.json')
    assert a['source']==_hash(Path(A.__file__)) and a['summary']==_hash(T.ROOT/'summary.json')
    assert s['protocol']==_hash(T.PLAN) and s['transfer']
    data = {}
    for k,r in s['results'].items():
        assert sum(r['scores'])==r['total']==r['coverage']['answered']
        assert sum(r['scores'][:6])==r['first_six']
        data[k] = []
        for i,h in enumerate(r['files']):
            f = T.ROOT/f'{k}-{i:02}.json.gz'
            assert h==_hash(f)
            z = _read(f)
            assert z['start']['n']==(state if i else p['start']['n'])
            state = z['end']['n']
            data[k].append(z['point'])
        assert state==r['end']
    for k,r in s['paired'].items():
        subset = A.compare(data['carry'],data[k])
        assert subset=={v:r[v] for v in subset}
    assert s['paired']['cold']['minimum']==9 and s['paired']['locked']['minimum']==-2
    assert len(s['paired']['cold']['excluded'])==1


def test_native_course_verification():
    from scripts.experimental import tt866_course_replay as R
    s = _read(R.ROOT/'summary.json')
    assert all(_hash(Path(k))==v for k,v in s['pins'].items())
    assert len(s['rows'])==12 and s['paid']==s['replies']==82
    assert s['samples']==76460 and s['nearest']>.015
    for i,r in enumerate(s['rows']):
        f = R.ROOT/f'replay-{i:02}.json.gz'
        assert _hash(f)==r['file']
        a = _read(f)['native']
        q = _read(T.ROOT/f'carry-{i:02}.json.gz')['point']
        for k in ('actions','events','placements'):
            assert a[k+'_sha256']==R.digest_json(q[k])
        assert a['clearance']['clear'] and not a['clearance']['penetration_samples']


def test_learned_opening_detection_and_native_commands():
    from scripts.experimental import tt868_opening_clearance as B
    s = _read(B.V.ROOT/'summary.json')
    assert s['advance'] and s['protocol']==_hash(B.V.PLAN)
    assert s['stats']['expected']['misses']==[3006,11475]
    assert not s['stats']['base']['misses']
    p = _read(B.PLAN)
    t = _read(B.ROOT/'summary.json')
    assert t['advance'] and t['stats']==B.N.stats(t['rows'])
    assert t['stats']['legal']==[2,4,1]
    for v,r in zip(p['rows'],t['rows'],strict=True):
        z = r['branch']
        assert z['net']==v['base'] and z['radius']==v['radius']
        assert v['assignment']==r['assignment'] and v['expected']<1.06
        for a in z['results']:
            assert a['replayed'] and len(a["events"])==64 and all(abs(u[5])<1e-12 and max(map(abs,u))<=.8 for u in a["tape"])


def test_net_target_comparison():
    from scripts.experimental import tt869_departure_target as D
    f = D.ROOT/'rows.json.gz'
    s = _read(D.ROOT/'summary.json')
    assert s['protocol']==_hash(D.PLAN) and s['rows']==_hash(f)
    reports = [D.stats([r for r in _read(f) if r['n'] in ids]) for ids in ((1,2,3),(4,5))]
    assert reports==s['reports'] and not s['advance']
    assert all(r['results']['early']['matched']<r['results']['late']['matched'] for r in reports)


def test_first_delivery_only():
    from scripts.experimental import tt870_opening_protection as B
    s = _read(B.ROOT/'summary.json')
    assert not s['advance'] and s['protocol']==_hash(B.PLAN)
    assert s['stats']==B.X.M.stats(s['scores']) and s['stats']['zeros']==1
    assert s['lifts']==s['live']==[1,3,13,23]
    state = _read(B.LAST)['end']
    for i,h in enumerate(s['files']):
        f = B.path(i)
        z = _read(f)
        assert _hash(f)==h and state==z['start']
        if z['physical']:
            g = z['physical']
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            credits = [c for p in g['points'] for c in p['credit']]
            assert [j for j,c in enumerate(credits) if 'lift' in (c['eligibility'] or {})]==[0]
            assert credits[0]['legal'] and g['returns']==s['scores'][i]
        state = z['end']
    assert state['n']==[148,4588]
