import numpy as np
from scripts.continual import departure_inverse as job,departure_inverse_score as scoring


def test_reference_edits():
    limits = np.tile([.06,-1.,1.],(5,1)).T
    u = np.random.default_rng(1).uniform(-.8,.8,(46,5))
    ref = np.ones(5)*.89
    out = job.apply(u,ref,limits,23.,np.vstack((np.zeros(10),job.PROBES)))
    assert abs(out).max()<=.8
    np.testing.assert_allclose(out[0],u,atol=1.e-12)
    np.testing.assert_allclose(out[:,:9],np.broadcast_to(u[:9],out[:,:9].shape),atol=1.e-12)


def test_inverse_linear_system():
    velocity = np.array([.1,3.2,2.35])
    jac = np.random.default_rng(15).normal(0,.1,(10,3))
    values = [dict(hit=True,exit=velocity+z@jac,position=[.1,-1.6,1.1])
              for z in np.vstack([np.zeros(10),job.PROBES])]
    for o in job.inverse(values,-1):
        assert o['pairs']==10 and np.linalg.norm(o['z'])<=2.000001
        np.testing.assert_allclose(o['z']@jac,o['pred'],atol=1.e-12)
        assert np.linalg.norm(np.subtract(o['pred'],o['want']))<np.linalg.norm(o['want'])


def test_departure_scores():
    d = scoring.report()
    assert d==job._read(job.ROOT/'results.json')
    assert all(job.digest(f)==k for f,k in d['pins'].items())
    for p in d['panels']:
        for row in p['scores'].values():
            assert row['stable']<=row['legal']<=row['hit']<=p['n']
            assert row['legal']==p['scores']['base']['legal']+row['saved']-row['lost']
