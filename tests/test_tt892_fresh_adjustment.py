from scripts.experimental import tt892_fresh_adjustment as C
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_preassigned_deck():
    old = _read(C.E.PLAN)
    with C.context():
        p = C.E.check()
        assert p['start'] == _read(C.LAST)['end']
        assert p['start']['n'] == [172, 5638] and len(p['start']['lessons']) == 187
        assert p['rule'] == _read(C.Q.PRIOR)['rule']
        assert p['roles'] == list(C.ROLES)
        deck = p['deck']
        assert len(deck['assessment']) == 24
        assert [v['exposure'] for v in deck['assessment']] == ['compact', 'lateral']*12
        unique = set(deck['fingerprints'].values())
        assert len(unique) == 40 and unique.isdisjoint(old['deck']['fingerprints'].values())


def test_stock_audit():
    a = _read(C.ROOT/'audit-stock.json')
    assert a['protocol'] == _hash(C.PLAN)
    s = a['result']
    assert s['total'] == 112 and s['median'] == 2
    with C.context():
        assert [_hash(C.E.path('stock',i)) for i in range(24)] == s['files']


def test_native_witness_232():
    from pathlib import Path
    z = _read(C.ROOT/'witness-02.json.gz')
    assert all(_hash(Path(f)) == h for f,h in z['pins'].items())
    with C.context():
        p = C.E.check()
        state = p['start']
        for i in range(3):
            g = _read(C.E.path('carry',i))
            assert g['start'] == state and not g['donor'] and g['protocol'] == _hash(C.PLAN)
            assert C.E.S.match.verify_stream(g,p['deck'],i) == g['returns']
            assert g['points'][-1]['reason'] == 'arm_fault'
            assert g['trace'][0]['digest'] == C.W.digest_json(state)
            state = g['end']
    assert z['assigned'] == p['deck']['assessment'][2]['id'] == 13480
    assert state['n'] == z['end'] == [175,5912] and len(state['lessons']) == 190
    assert z['stretches'] == [232] and z['returns'] == z['replies'] == g['returns'] == 232
    assert len(g['points']) == len(z['points']) == 1
    proof,pt = z['points'][0],g['points'][0]
    assert C.W.W.validate_record(proof,pt,0)['closing'] == 232
    assert z['controls'] == len(pt['actions']) == 22510
    for k in ('actions','events','placements'):
        assert proof[k+'_sha256'] == C.W.digest_json(pt[k])
    c = proof['clearance']
    assert c['clear'] and not c['penetration_samples']
    assert z['samples'] == c['native_steps_and_final'] == 180078
    assert z['nearest'] == c['nearest']['signed_m'] > .0147
