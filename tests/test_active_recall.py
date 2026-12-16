import numpy as np
from scripts.continual import active_recall as policy,active_recall_score as score


def test_memory_mixture_preserves_uncertainty_including_mean_change():
    a = (np.zeros(2),np.eye(2))
    b = (np.array([2.,-2.]),np.eye(2)*.5)
    for w,state in ((0.,a),(1.,b)):
        for actual,expected in zip(policy.interpolate(a,b,w),state,strict=True):
            np.testing.assert_array_equal(actual,expected)
    m,c = policy.interpolate(a,b,.5)
    np.testing.assert_array_equal(m,[1.,-1.])
    np.testing.assert_array_equal(c,[[1.75,-1.],[-1.,1.75]])


def test_evidence_uses_current_motion_even_after_strong_prior():
    class Plant:
        def step(self,prev,q,before,current,goal):
            return goal
    limits = np.array([[.05]*5,[-1.]*5,[1.]*5])
    u = np.tile([.5,-.4,.3,-.2,.1],(12,1))
    q = policy.midcourse.motor.reconstruct(np.eye(5)[None],u,np.zeros(5),limits)[0]
    m = policy.Evidence((Plant(),None))
    m.memory.mean = (.8*np.eye(5)).ravel()
    m.total = 200.
    m.update(q,q[0],u,limits)
    assert m.total==m.last<0 and m.weight()<.5 and m.memory.n==1
    assert np.linalg.eigvalsh(m.memory.cov).min()>0


def test_active_recall_trajectories():
    assert score.report()==score._read(policy.ROOT/'results.json')
