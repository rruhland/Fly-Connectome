import numpy as np

from scripts.continual import settle_credit as exp


def sample():
    return [exp.view.lens.Mark(i*32.-10,i*32.,z,float(i)/3)
            for i,z in enumerate((11,11,10,8,5,2,3,4,5,4,3,1,2),-2)]


def parameters():
    return dict(duration=[192.]+[0.]*11, observed=[192.,256.], value=[0.,1.],
                mean=.5, side=[0.]*12)


def test_online_selection_changes_only_from_completed_lessons():
    model = parameters()
    prior = [0.,0]
    f = sample()
    assert exp.selector(f[:6],model,prior,'online') is None
    d = exp.selector(f[:7],model,prior,'online')
    assert not d['use'] and prior==[0.,0]
    assert exp.update(f,prior,d)==192.
    assert prior==[0.,1]
    assert exp.selector(f[:7],model,[100.,1],'online')['use']
    assert not exp.selector(f[:7],model,[100.,1],'prior')['use']


def test_no_learning_from_an_unconfirmed_second_low():
    f = sample()[:-1]
    mem = [123.,4]
    assert exp.update(f,mem,dict(estimate=50.)) is None
    assert mem==[123.,4]


def test_return_law_and_spin_independent_of_forecast():
    for group in range(4):
        a = [exp.level(group,k) for k in exp.OFFERS]
        assert a[0]==a[1]==a[4]==a[5] and a[2]==a[3]!=a[0] and a[-1] is None
    pairs = [exp.launch(exp.FIRST+g*9+j) for g in range(4) for j in range(6)]
    assert set(np.sign(v*w[0]) for v,w in pairs)=={-1,1}
