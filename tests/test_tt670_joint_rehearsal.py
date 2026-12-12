import numpy as np
from scripts.experimental import tt670_joint_rehearsal as T
from scripts.experimental.tt670_report import counts


def test_both_kinds_of_error_are_counted_separately():
    assert counts(np.array([True,True,True,False,False]),np.array([True,True,False,True,False]))==dict(
        legal=3,fault=2,hits=2,detected=1)


def test_no_postcue_body_readings_needed():
    row = next(T.D.prior.records("practice"))
    h = row["history"][:T.ONSET+11]
    limits = T.D.prior.limits()
    def zero(i,x,q,prev,ref):
        return np.zeros(6)
    with T.D.E.grade_environment() as grader:
        a = T.prepare(grader,h,limits,zero)
        clean = h[:T.ONSET+1]+[dict(x=v["x"]) for v in h[T.ONSET+1:]]
        b = T.prepare(grader,clean,limits,zero)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(a[2],h[T.ONSET]["ref"])
