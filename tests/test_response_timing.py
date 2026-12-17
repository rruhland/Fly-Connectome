import numpy as np
from scripts.continual import response_timing_score as score,response_timing as model


def test_no_lookahead_or_prior_to_body_cut():
    rng = np.random.default_rng(408)
    a = rng.uniform(-.8,.8,(11,46,5))
    for lead in (-3.,0.,2.45,4.):
        u = model.issue(a,lead)
        for n in (1,5,6,7,10):
            np.testing.assert_array_equal(model.issue(a[:n],lead)[:n],u[:n])
        np.testing.assert_array_equal(u[:model.CUT],model.issue(a,0.)[:model.CUT])
        assert abs(u).max()<=.8


def test_nominal_displacement_and_history():
    limits = np.tile([.05,-3.,3.],(5,1)).T
    u = np.tile([.3,.2,.1,0.,-.2],(6,1))
    q = np.vstack([np.zeros(5),np.cumsum(.05*u,axis=0)])
    assert abs(model.evidence(np.zeros(9),limits,q,u)[0])<1e-12
    z = model.evidence(np.zeros(9),limits,np.vstack([q[:1],q[:-1]]),u)[0]
    assert .8<z<1.1
    assert model.estimate(None,z)==z
    assert 0<model.estimate(0,z)<z


def test_native_timing_groups():
    d = score._read(score.ROOT/'results.json')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    for panel,expected in enumerate(d['panels']):
        data = score._read(score.ROOT/f'case-{panel}.json.gz')
        assert all(score.digest(k)==v for k,v in data['pins'].items())
        assert score.groups(data['rows'])==expected
        assert len(data['rows'])==(81,70)[panel]
        for r in data['rows']:
            for i,role in enumerate(model.ROLES):
                np.testing.assert_array_equal(r['commands'][i][:6],r['commands'][7 if role=='body' or role=='fixed' else 0][:6])
    assert score.assess(d['panels'])==d['decision']
