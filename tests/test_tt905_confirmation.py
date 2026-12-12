from scripts.experimental import tt905_confirmation as H
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_continuation():
    first = _read(H.C.PLAN)
    before = _read(H.AUDIT)['result']
    assert before['median'] >= 30 and before['zeros'] <= 1
    assert before['files'][-1] == _hash(H.LAST)
    with H.context():
        p = H.E.check()
        assert p['rule'] == first['rule'] and p['roles'] == first['roles']
        assert p['start'] == _read(H.LAST)['end']
        assert H.E.D.LAST == H.LAST and H.E.N == H.C.N == 48
        deck = p['deck']
        assert [v['exposure'] for v in deck['assessment']] == ['compact','lateral']*24
        new = set(deck['fingerprints'].values())
        assert len(new) == 64 and new.isdisjoint(first['deck']['fingerprints'].values())
        assert set(deck['fingerprints']).isdisjoint(first['deck']['fingerprints'])
        assert H.E.path('carry',47).parent == H.ROOT
    assert H.E.N == H.C.N == 24


def test_native_340():
    from pathlib import Path
    z = _read(H.ROOT/'witness-02.json.gz')
    assert all(_hash(Path(f)) == v for f,v in z['pins'].items())
    with H.context():
        p = H.E.check()
        state = p['start']
        for i in range(3):
            q = _read(H.E.path('carry',i))
            assert q['start'] == state and q['protocol'] == _hash(H.PLAN)
            assert q['complete'] and not q['donor']
            assert H.E.S.match.verify_stream(q,p['deck'],i) == q['returns']
            state = q['end']
    assert z['assigned'] == 7600
    assert [v['card']['id'] for v in q['points']] == [7600,3704]
    assert [v['reason'] for v in q['points']] == ['no_playable_feed','arm_fault']
    assert z['end'] == state['n'] == [199,7598]
    assert z['stretches'] == [0,340] and z['returns'] == z['replies'] == q['returns'] == 340
    count = 0
    for a,b in zip(z['points'],q['points'],strict=True):
        count = H.C.W.W.validate_record(a,b,count)['closing']
        assert a['controls'] == len(b['actions'])
        for k in ('actions','events','placements'):
            assert a[k+'_sha256'] == H.C.W.digest_json(b[k])
        assert a['clearance']['clear'] and not a['clearance']['penetration_samples']
    assert count == 340 and z['controls'] == sum(a['controls'] for a in z['points']) == 32697
    assert z['samples'] == sum(a['clearance']['native_steps_and_final'] for a in z['points']) == 261568
    assert z['nearest'] == min(a['clearance']['nearest']['signed_m'] for a in z['points']) > .01015


def test_complete_confirmation():
    from pathlib import Path
    from statistics import median
    s = _read(H.ROOT/'summary.json')
    assert s['panel_pass'] and s['acceleration'] and s['opponent_target']
    assert s['protocol']==_hash(H.PLAN) and s['auditor']==_hash(Path(H.A.__file__))
    with H.context():
        p = H.E.check()
        for role in H.ROLES:
            audit = _read(H.ROOT/f'audit-{role}.json')
            assert (audit['protocol'],audit['auditor'])==(s['protocol'],s['auditor'])
            a = s['results'][role]
            assert a==dict(audit['result'],different_openings=[])
            assert a['openings']==s['results']['carry']['openings']
            assert a['files']==[_hash(H.E.path(role,i)) for i in range(48)]
            assert a['counts']['faults']==len(a['scores'])==48
            assert a['total']==sum(a['scores']) and a['median']==median(a['scores'])
        a = s['results']['carry']
        state = p['start']
        for i,score in enumerate(a['scores']):
            g = _read(H.E.path('carry',i))
            assert g['complete'] and g['start']==state and not g['donor']
            assert g['protocol']==s['protocol'] and g['points'][-1]['reason']=='arm_fault'
            assert H.E.S.match.verify_stream(g,p['deck'],i)==score
            state = g['end']
    assert state['n']==a['end']==[244,10167] and len(state['lessons'])==345
    assert a['median']==40.5 and a['reached']==30 and a['zeros']==1
    assert [(h['median'],h['zeros']) for h in a['halves']]==[(30.5,1),(46.5,0)]
    assert a['total']==2930 and sum(a['replies']['answers'])==2923
    assert a['workspace']['grid']['offered']==31
    assert a['workspace']['contacts']['z']['touch']==[14,2964,0]
    assert s['results']['cold']['first_net']==3
    assert s['results']['locked']['changes'][0]['scores']==[80,1]
