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
