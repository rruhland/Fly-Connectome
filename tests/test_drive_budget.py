import numpy as np
from scripts.continual import drive_budget_score as s


def test_minimum_norm_saturates_and_rejects_unattainable_speed():
    lever = np.array([[1.,2.],[1.,2.],[1.,2.]])
    hi = np.array([[1.,1.],[1.,.2],[.1,.1]])
    ok,r = s.job.allocate(lever,-hi,hi,np.ones(3))
    np.testing.assert_array_equal(ok,[True,True,False])
    np.testing.assert_allclose(r[:2],[[.2,.4],[.6,.2]])


def test_reserve_approach_and_follow_through():
    limits = np.array([[.1]*5,[-1.]*5,[1.]*5])
    q = np.array([[.9,0.,-.9,0.,0.]])
    lo,hi = s.job.bounds(q[0],limits,q,np.array([20]))
    np.testing.assert_allclose(hi[0,:3],[.05,.08,.025])
    np.testing.assert_allclose(lo[0,:3],[-.025,-.08,-.05])
    tape = s.job.ramp(q[0],limits,q,np.array([20]),hi)
    assert abs(tape).max()<=.8
    path = q[:,None]+.1*np.cumsum(tape,axis=1)
    np.testing.assert_allclose(path[:,17],q,atol=1.e-10)
    assert abs(path).max()<=1.+1.e-10


def test_recount_every_earned_approach():
    out = s.report()
    assert out==s._read(s.ROOT/'results.json')
    assert out['passed']==dict(rate=False,opportunity=True)
    for p in out['panels'].values():
        assert p['high']['physics']['misses']['above']==p['high']['miss']
        for key,y in p['all']['scores'].items():
            a,b,g,l = y['inputs']
            assert b==a+g-l
            assert y['all']['union']==a+g
            assert len(y['recoveries'])==sum(p[k]['scores'][key]['missed']['union'] for k in ('high','low'))
