import numpy as np
import pytest
from scripts.continual import direction_memory as agent,direction_memory_score as check


def test_minimum_observation_window():
    with pytest.raises(ValueError):
        agent.sense(None,None,None,np.zeros((7,5)),np.zeros((8,5)),True)


def test_prefix_write_and_omit():
    store = agent.Store()
    a,b = np.eye(5)[:2]
    lesson = a,.12*b
    other = b,.09*a
    single = store.read(lesson)
    store.write(lesson)
    np.testing.assert_allclose(single,store.read(),atol=1.e-14)
    np.testing.assert_allclose(np.eye(5),store.read(role='omit'),atol=1.e-14)
    store.write(other)
    np.testing.assert_allclose(single,store.read(role='omit'),atol=1.e-14)
    np.testing.assert_allclose(single[:,0],store.read()[:,0],atol=1.e-14)
    assert store.n==2


def test_direction_memory_evidence():
    d = check._read(check.ROOT/'results.json.gz')
    assert all(check.digest(k)==v for k,v in d['pins'].items())
    assert d['passed']==check.assess(d['groups'])
    for i,g in enumerate(d['groups']):
        rows = check._read(check.ROOT/f'case-{i}.json.gz')['rows']
        assert check.summary(rows)==g
        for r in rows:
            u = np.asarray(r['issued'])
            np.testing.assert_array_equal(u[:,:6],np.repeat(u[:1,:6],len(u),axis=0))
            assert abs(u).max()<=.8
