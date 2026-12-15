import numpy as np
from scripts.continual import expiry as e,expiry_score as j


def test_deadline_causal_prefix():
    limits = np.array([[.1]*5,[-2.]*5,[2.]*5])
    def run(wait):
        return e.program(np.zeros(5),limits,np.ones(5),-np.ones(5),4,wait,8,
                         dict(pose=(np.ones(5),np.zeros(5),0.)),dict(goal=np.zeros(5)),'timed')
    a,left = run(4)
    b,right = run(7)
    assert left and not right
    np.testing.assert_array_equal(a[:4],b[:4])
    assert (b[4,:5]<0).all() and (a[4,:5]>0).all()


def test_scores():
    assert j.report()==j._read(j.ROOT/'results.json')
