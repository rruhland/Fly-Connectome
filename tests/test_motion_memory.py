from dataclasses import replace
import numpy as np
from scripts.continual import motion_memory as m,motion_memory_score as s


def test_no_endpoint_or_outcome_in_query():
    rng = np.random.default_rng(11)
    q = rng.normal(size=(13,5))*.03
    step = m.Stroke(32,True,True,False,12,q,q*1.1)
    other = replace(step,win=False,q=q.copy())
    other.q[7:] += .04
    agent = m.Learner()
    agent.observe(step,True)
    np.testing.assert_array_equal(agent.predict(step),agent.predict(other))
    assert not agent.memory['faults'].store and not agent.memory['cold'].store
    agent.observe(other)
    assert [len(a.store) for a in agent.memory.values()]==[2,1,1,1,1]
    assert agent.memory['carry'].matrix()[0].shape[:2]==(5,12)


def test_forecasts_and_gates():
    d = s._read(s.ROOT/'results.json')
    actual = s.report()
    for r in (d,actual):
        r.pop('cpu')
    assert d==actual
    assert d['useful'] and d['better_global'] and not d['online']
    assert d['panels']['games']['earned_n']==22
