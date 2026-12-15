import numpy as np
from scripts.continual import pose_context as p


def test_local_equivalence_and_position_separation():
    rng = np.random.default_rng(107)
    old,new = p.l.Local(),p.Bank()
    for _ in range(63):
        q = rng.normal(size=5)*.02
        obs = p.packet(q*.8,q,q,q*1.3)
        np.testing.assert_allclose(new.predict(obs),old.predict(obs),atol=1.e-13)
        old.write(obs,q*1.2)
        new.update(obs,q*1.2)
    agent = p.Agent('pose',[(obs,q)])
    assert agent.issue(obs,False)[0]==0
    assert agent.issue(p.packet(q,q+1,q,q),True)[0]==1


def test_recount_and_no_supplied_task_label_needed():
    a,b = p.report(),p._read(p.ROOT/'results.json')
    for d in (a,b):
        d.pop('cpu')
        assert d['passed']
        for panel in d['panels'].values():
            r = panel['roles']
            assert r['pose']==r['oracle']
            assert r['pose']['first']==r['reset']['first']
            assert r['pose']['table']==r['reset']['table']
    assert a==b
