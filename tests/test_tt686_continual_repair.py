import numpy as np
from scripts.experimental import tt686_continual_repair as T


def test_projected_learning_preserves_earlier_goals_even_without_replay():
    rng = np.random.default_rng(686)
    x = rng.normal(size=(35,6))*.2
    labels = rng.normal(size=(35,50))
    m = T.Memory()
    for k,y in zip(x,labels,strict=True):
        assert m.learn(k,y-m.delta(k))
    assert not m.learn(x[3],np.ones(50))
    np.testing.assert_allclose([m.delta(k) for k in x],labels,rtol=0,atol=1.e-8)


def test_paid_action_is_protected_before_revealing_any_answer():
    k = np.zeros(6)
    m = T.Memory()
    assert T.update(m,k,np.zeros(50),True,None)=="kept"
    m.learn(k+.08,np.ones(50))
    np.testing.assert_allclose(m.delta(k),0,atol=1.e-12)
    np.testing.assert_allclose(m.delta(k+.08),1,atol=1.e-12)


def test_corrective_lesson_and_restoration_of_overwritten_success():
    m = T.Memory()
    k = np.zeros(6)
    v = dict(grades=[[[1,0,0],[2,1,1]]]*3,chosen=dict(prior=1),final=[0,1],
             original=np.zeros(50),targets=dict(prior=np.ones(50)))
    assert T.update(m,k,m.delta(k),False,v)=="coached"
    k2 = k+.12
    assert m.delta(k2)[0]>.1
    v["grades"][0][0][1] = 1
    assert T.update(m,k2,m.delta(k2),False,v)=="restored"
    np.testing.assert_allclose(m.delta(k),1,atol=1.e-12)
    np.testing.assert_allclose(m.delta(k2),0,atol=1.e-12)
