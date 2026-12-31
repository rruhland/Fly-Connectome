import numpy as np

from scripts.continual import desk_lessons60 as m
from scripts.continual import desk_lessons60_panel as panel


def test_current_and_frozen_are_separate():
    x=np.ones(5)
    history=np.array([.8,.015,-.2,.7])
    a,b,c=[m.context(x,history,k) for k in ("full","erase","opposite")]
    np.testing.assert_array_equal(a[:,:5],c[:,:5])
    np.testing.assert_array_equal(b[0,5:],0.)
    np.testing.assert_array_equal(a[0,5:8],-c[0,5:8])
    assert a[0,-1]==c[0,-1]==.7


def test_counterfactual_teacher_absent():
    inputs=panel.inputs()
    learner=panel.player("learned",panel.live.prior.player("curve"),inputs)
    assert not hasattr(learner,"actions")
    assert not hasattr(learner,"labels")
    a=panel.player("static",panel.live.prior.player("curve"),inputs)
    assert a.learned is None


def test_bound_and_missing_signal():
    rng=np.random.default_rng(44)
    rates=rng.normal(size=(30,3))*100
    a=m.train(np.ones((30,8)),rates,np.ones(30))
    z=np.zeros(3)
    out=a.rate(np.ones(4),m.CENTER,"full",z,np.full(3,34.),z)
    assert np.max(out)<=0. and np.min(out)>=-3.
    out=a.rate(np.ones(4),m.CENTER,"full",z,np.full(3,-34.),z)
    assert np.min(out)>=0.


def test_appearance_counterfactual_has_same_draws():
    a,_,k=panel.prepare(0,"pilot")
    b,_,s=panel.prepare(0,"pilot")
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(k,s)
    assert not np.array_equal(a,panel.prepare(0,"training")[0])
