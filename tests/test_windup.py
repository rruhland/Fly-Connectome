import numpy as np
from scripts.continual import windup as job,windup_score as s


def test_time_to_plane_only_when_incoming():
    tick = lambda y,vy:dict(x=[0,y,1,0,vy,0])
    pre = [dict(x=None),tick(-.3,4),tick(.21,-4),tick(.10,-4),tick(-.01,-4)]
    assert job.cue(pre[:3])==0
    assert job.cue(pre)==2
    assert job.cue([tick(-.4,-.8)])==0


def test_feedback_filters_and_no_future_information():
    brain = job.Forecast()
    x,sign = job.features([.1,0.,1.,0.,-3.,0.],np.zeros(5))
    limits = np.array([[.1]*5,[-1.]*5,[1.]*5])
    raw = np.zeros(5)
    before = brain.predict(x,raw,sign,limits)
    brain.observe(x,np.ones(5),np.ones(7,bool),True)
    practice = brain.predict(x,raw,sign,limits)
    brain.observe(x,-np.ones(5),np.zeros(7,bool),False)
    test = brain.predict(x,raw,sign,limits)
    assert not before.any()
    np.testing.assert_array_equal(brain.n,[0,0,1,2,1,1,1])
    np.testing.assert_array_equal(practice[[2,5]],test[[2,5]])
    assert not test[3].any() and not test[1].any() and test[4].any()


def test_recount():
    result = job._read(job.ROOT/'results.json')
    assert result==s.report()
    assert result['advance'] and not result['update']
    assert result['net']['ordinary']==4 and result['net']['immediate']==-1
