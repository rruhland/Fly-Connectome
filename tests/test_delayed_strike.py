import numpy as np
from scripts.continual.delayed_strike_score import agent,report,ROOT,_read


def test_commit_can_act_without_later_observations():
    f = np.array([.1,1.3,.3,.5,-3.,0.])
    np.testing.assert_array_equal(agent.feature(f,None,None,'commit'),agent.early.key(f))
    assert agent.feature(f,f,None,'no_body').shape==(12,)
    assert agent.feature(f,None,np.zeros(10),'no_update').shape==(22,)


def test_fixed_preparation_and_recount():
    r = report()
    assert r['actions']==_read(ROOT/'results.json')['actions']
    assert not r['passed']
    assert all(p['prep_changed']['same_no_body']==0 for p in r['panels'])
