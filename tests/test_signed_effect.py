import numpy as np

from scripts.continual import signed_effect as model, signed_effect_score as grade


def test_signed_effect_is_a_command_difference():
    w = np.arange(24).reshape((3,8))*.01
    for k in (2,3,4):
        h = k+.5
        assert np.isclose(model.response(w,h,True),model.response(w,h)-model.response(w,h-1))


def test_learning_uses_complete_intervals_and_separates_memory():
    m = model.History()
    m.begin()
    initial = m.effect(2.4)
    m.observe([.1,.2,.3])
    m.accept(np.array([1,1,1]))
    np.testing.assert_array_equal(initial,m.effect(2.4))
    for _ in range(4):
        m.observe([1,1,1])
        m.accept(np.array([1,1,1]))
    fitted = m.effect(2.4)
    assert fitted[0]==fitted[1] and fitted[2]==fitted[3]!=fitted[1]
    m.begin()
    assert m.effect(2.4)==[initial[0],fitted[3],initial[0],fitted[3]]


def test_early_deadline_and_late_resets():
    e = dict(n=1,request=dict(time=.6))
    assert model.deadline(e,0)[0]==2 and model.deadline(e,.09) is None
    assert model.deadline(dict(e,n=0),0) is None
    assert model.deadline(dict(e,n=3),0) is None


def test_increment_keeps_future_steps_except_clipping():
    u = np.arange(12)[:,None]*np.ones((1,5))
    u[9:]=u[8]
    x,block = grade.actions(u,4,1,np.zeros(3),9,np.full(9,4),False)
    assert not block
    np.testing.assert_array_equal(x[4:,1:4],u[4:,1:4]+1)
    y,block = grade.actions(u,4,1,np.zeros(3),9,np.full(9,4),True)
    assert not block
    np.testing.assert_array_equal(y[5:],u[5:])
    assert grade.actions(u*8,4,1,np.zeros(3),9,np.full(9,4),True)[1]=='step'
