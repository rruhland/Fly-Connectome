import numpy as np
from scripts.continual import visual_mapping_score as score
from scripts.continual.visual_trial import agent


def test_orientation_is_learned_not_assumed():
    rng = np.random.default_rng(194)
    p = rng.uniform(.1,.9,(8,7,7))
    s = p*rng.uniform(-.9,.9,p.shape)
    prob = np.full((8,7),1./7)
    a = agent.decide('full',prob,p,s,.88,1)
    paid = np.arange(8)%2==0
    target = paid&(np.arange(8)%3==0)
    def learn(x):
        return agent.update('full',prob,p,s,x,1,a,paid,target)
    np.testing.assert_allclose(learn(.88),learn(-.88)[:,::-1],atol=1.e-12)
    assert np.allclose(learn(.88).sum(1),1.)
    np.testing.assert_array_equal(agent.decide('full',learn(.88),p,s,-1.42,-1),
                                  agent.decide('full',learn(-.88),p,s,1.42,-1))


def test_recount_and_cross_launch_effects():
    r = score.report()
    assert r==score._read(score.ROOT/'results.json')
    assert r['passed'] and not r['both']
    for panel in r['panels'].values():
        assert sum(v['n'] for v in panel['effects'].values())==22
        assert panel['roles']['reset']['probes']==panel['roles']['full']['probes']
        assert panel['roles']['full']['total'][1]>panel['roles']['wins']['total'][1]
