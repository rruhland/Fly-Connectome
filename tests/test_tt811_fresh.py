from scripts.experimental import tt811_fresh_intercept as J
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_fresh_intercept_design_and_memory():
    p = _read(J.PLAN)
    deck = p['deck']
    old = _read(J.F.PLAN)['deck']
    assert len(deck['assessment'])==24
    assert len(set(deck['fingerprints'].values()))==40
    assert not set(deck['fingerprints'].values()).intersection(old['fingerprints'].values())
    assert all(_hash(J.Path(k))==h for k,h in p['pins'].items())
    assert p['start']==_read(J.WARM)['end']
    for role in J.ROLES:
        with J.context(role):
            assert J.F.path(role,0).parent==J.ROOT
            assert J.G.L.D.Field is (J.D.M.Motor if role=='prior' else J.D.Motor)
            initial = J.F.memory(role,p)
            if role in ('carry','locked','prior'):
                assert initial.state()==p['start']
            else:
                assert initial.n==[0,0]


def test_verified_censored_observation_preserves_failure():
    z = _read(J.D.ROOT/'TT775-07.json.gz')
    with J.context():
        m = J.G.L.D.Field()
        s = J.C.Memory('carry',z['start'])
        final,trace = J.verify(z,m,s,True)
    assert trace==z['trace'] and final.state()==z['end']
    assert not trace[-1]['legal'] and trace[-1]['clock'] is None
    assert s.state()==z['start']
