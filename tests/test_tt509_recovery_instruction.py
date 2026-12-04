"""The fixed training perturbation is sparse, teacher-owned and actuator-feasible."""
import numpy as np

from scripts.experimental import tt509_recovery_instruction as s


def test_exact_error_direction_and_native_interval():
    p=s.Pulses()
    x=[0.,-.60,1.,0.,-4.,0.]
    teacher=np.array([.8,-.8,.4,-.2,.3,0.])
    pupil=np.array([-.8,.7,-.4,-.1,.2,0.])
    sent=p.issue(20,0,0,True,x,teacher,pupil,1)
    delta=sent-teacher
    err=pupil-teacher
    assert np.isclose(np.max(abs(delta)),s.PEAK)
    assert np.allclose(delta,err*(s.PEAK/max(abs(err))))
    assert np.all(abs(sent)<=.8)
    assert np.allclose(p.rows[20]["teacher_intent"],teacher)


def test_never_pulses_without_teacher_ownership_or_restarts_a_paid_receipt():
    p=s.Pulses(); x=[0.,-.60,1.,0.,-4.,0.]; zero=np.zeros(6); u=np.repeat(.8,6)
    assert np.array_equal(p.issue(2,0,0,False,x,zero,u,1),zero)
    assert np.array_equal(p.issue(3,0,0,True,x,zero,u,0),zero)
    for t,oi,age in [(4,0,0),(5,0,1),(6,0,2),(9,0,0),(14,1,0),(15,1,1),(24,2,0)]:
        p.issue(t,oi,age,True,x,zero,u,1)
    assert list(p.rows)==[4,5,14,15]
