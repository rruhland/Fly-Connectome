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
