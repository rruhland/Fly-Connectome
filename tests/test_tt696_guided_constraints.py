import numpy as np
from scripts.experimental import tt696_guided_constraints as T


def test_constraints_coexist_in_orthogonal_action_directions():
    zero = np.zeros(2)
    lessons = [(0,zero,np.array([1.,0.])),(0,zero,np.array([0.,1.]))]
    guided,full = T.fit(np.ones((1,1)),lessons)
    np.testing.assert_allclose(guided[0],np.full(2,.9/(1.+T.REG)))
    np.testing.assert_allclose(full[0],np.full(2,.9/(2.+T.REG)))


def test_already_satisfied_constraint_does_not_impose_reverse_motion():
    lessons = [(0,np.array([-2.,0.]),np.array([-1.,0.]))]
    guided,full = T.fit(np.ones((1,1)),lessons)
    np.testing.assert_array_equal(guided,0.)
    assert full[0,0]<0.


def test_repair_to_restore_success_can_oppose_previous_lesson():
    lessons = [(0,np.zeros(2),np.array([1.,0.])),(1,np.array([1.,0.]),np.zeros(2))]
    gram = T.kernel(np.eye(2),np.eye(2))
    guided,_ = T.fit(gram,lessons)
    y = gram@guided
    assert y[0,0]>.7 and y[1,0]<.3
    np.testing.assert_array_equal(y[:,1],0.)


def test_trial_summary_keeps_gains_losses_and_setup_distinct():
    y = np.array([[[0,0,0],[0,1,.9]],[[0,1,1.1],[0,0,0]]])
    assert T.summary(y)==dict(legal=[1,1],high=[1,0],gain=[0,1],loss=[0,1])
