import numpy as np

from scripts.experimental.tt485_completion_fade import Phase, State, correct


def camera(y,vy):
    return np.array([.18,y,1.02,.43,vy,.35])


def test_phase_resets_on_actual_camera_turn_and_never_uses_contact_or_score():
    p=Phase()
    for _ in range(6):
        p.observe(camera(-1.01,-3.2))
        assert not p.near()
    p.observe(camera(-1.01,-3.2))
    assert p.near()
    assert not p.near(-1.11)
    p.observe(camera(-1.12,-3.2))
    assert p.near(-1.11)
    p.observe(camera(-1.,3.1))
    assert not p.near()
    assert p.age==0


def test_completion_anchor_depends_on_actually_issued_history_not_teacher_labels():
    a=State(np.zeros(6));b=State(np.zeros(6))
    actual=np.r_[[.3,-.5,.22,-.4,.6],0.]
    a.issued(actual);b.issued(-actual)
    q=np.zeros(6);ref=q.copy();nominal=np.full(6,.12);stride=np.full(6,.08)
    f,u=a.observe(camera(-1.07,-3.6),q,ref,nominal,stride)
    g,v=b.observe(camera(-1.07,-3.6),q,ref,nominal,stride)
    assert f.shape==g.shape and np.any(f!=g)
    assert np.allclose(u-v,1.16*actual[:5])


def test_completion_never_changes_gripper_or_exceeds_nominal_rails():
    class Large:
        def predict(self,x):
            return np.ones((1,5))*2
    s=np.full(6,.08);l=np.full(6,-1.);h=np.full(6,1.)
    q=np.array([.99,0.,0.,0.,0.,0.])
    u=correct(Large(),np.zeros(30),np.full(5,.4),q,s,l,h)
    assert u[0]<.13 and np.max(u)<=.8 and u[5]==0.
