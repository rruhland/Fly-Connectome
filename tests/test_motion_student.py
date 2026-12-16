import numpy as np
from scripts.continual import motion_student as motor, student_score as audit


class Arm:
    def pose(self,q):
        return np.array([[0,0,0,0,1,0]])

    def tangent(self,q):
        return np.eye(6,5)


def test_encoder_input_and_reverse_training_do_not_leak_into_controls():
    limits = np.array([[.08]*5,[-1.]*5,[1.]*5])
    q = np.zeros(5)
    x,_ = motor.features(Arm(),q,q,q,5,0.,limits,np.eye(3)[1],True)
    w = np.zeros((len(x),5))
    w[7,0] = 1.
    for role in motor.ROLES[:-1]:
        a = motor.Direct(role,Arm(),limits,q,0.,np.eye(3)[1],{role:w})
        first = a.step(q,q,5)
        second = a.step(q+.04,q,5)
        assert np.array_equal(first,second)==(role not in ('student','reverse'))


def test_reconstruct_student():
    assert audit.report()==audit._read(audit.ROOT/'results.json')
