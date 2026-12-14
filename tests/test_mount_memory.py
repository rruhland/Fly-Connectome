import numpy as np
from scripts.continual import mount_memory as m


def test_different_outcome_likelihoods_and_ablations():
    p = np.array([[.8,.1],[.2,.9]])
    for win,role in [(True,'wins'),(False,'mistakes')]:
        for name in ('carry','wins','mistakes','mixture'):
            agent = m.Recall(p,name)
            agent.observe(0,win)
            expected = ([.8,.2] if win else [.2,.8]) if name in ('carry',role) else [.5,.5]
            np.testing.assert_allclose(agent.belief,expected)


def test_hidden_outcomes_and_other_body_invisible():
    p = np.array([[.85,.1],[.2,.96]])
    rng = np.random.default_rng(0)
    y = rng.random((2,20,2))<.5
    order = np.arange(20)%2
    for role in m.ROLES:
        move,history = m.sequence(p,y,order,role)
        changed = ~y
        changed[order,np.arange(20),move] = y[order,np.arange(20),move]
        now,updated = m.sequence(p,changed,order,role)
        np.testing.assert_array_equal(move,now)
        assert history==updated


def test_recorded_choices_recomputed():
    assert m.report()==m.read(m.ROOT/'results.json')
