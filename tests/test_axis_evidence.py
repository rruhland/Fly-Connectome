from unittest.mock import patch
import numpy as np
import pytest
from scripts.continual import axis_evidence as agent,axis_evidence_score as check


def test_channel_score():
    rng = np.random.default_rng(781)
    q = rng.normal(size=(7,5))*.1
    limits = np.stack([np.full(5,.05),-np.ones(5),np.ones(5)])
    u = rng.uniform(-.8,.8,(6,5))
    fast = agent.sense(None,limits,q[0],u,q,True)
    assert fast.shape==(5,21)
    for i,row in enumerate(fast):
        for h,change in enumerate(agent.CHANGES):
            m = np.eye(5)
            m[i] += change
            ref = agent.model.reconstruct(m[None],u,q[0],limits)
            prediction = agent.model.forecast(None,q,ref,'simple').reshape(-1,5)
            np.testing.assert_allclose(row[h],-.5*np.sum(((prediction-q[2:])[:,i]/.012)**2))
    with pytest.raises(ValueError):
        agent.sense(None,limits,q[0],u,q[1:],True)


def test_remember_one_and_omit():
    a,b = np.random.default_rng(997).normal(size=(2,5,21))*5
    store = agent.Store()
    initial = store.read(a)
    store.write(a)
    np.testing.assert_array_equal(store.read(b,'prior'),initial)
    np.testing.assert_array_equal(store.read(b,'omit'),store.read(b,'current'))
    np.testing.assert_array_equal(store.read(b,'recent'),store.read(b))
    store.write(b)
    np.testing.assert_allclose(store.prob.sum(1),1.)
    assert np.all(store.prob>=.02*agent.PRIOR)


def test_axis_rollup():
    d = check._read(check.ROOT/'results.json.gz')
    assert all(check.digest(k)==v for k,v in d['pins'].items())
    assert d['passed']['advance']
    with patch.object(check.old,'ROLES',agent.ROLES):
        for i,g in enumerate(d['groups']):
            rows = check._read(check.ROOT/f'case-{i}.json.gz')['rows']
            assert check.old.summary(rows)==g
            for r in rows:
                u = np.asarray(r['issued'])
                np.testing.assert_array_equal(u[:,:6],np.repeat(u[:1,:6],len(u),axis=0))
                assert abs(u).max()<=.8
