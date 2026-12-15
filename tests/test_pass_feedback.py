import numpy as np

from scripts.continual import pass_feedback as p


def test_disk_distance():
    normal = np.tile([0.,1.,0.],(4,1))
    gaps = np.array([[0,.003,0],[.106,0,0],[0,.046,0],[0,.046,.106]])
    np.testing.assert_allclose(p.disk_distance(gaps,normal),[0,.030,.040,.050])


def test_accept_clear_pass_only_with_unbroken_track():
    idx = np.arange(6)
    pose = np.tile([0.,0.,0.,0.,1.,0.],(6,1))
    x = np.tile([0.,0.,.16,0.,-3.,0.],(6,1))
    x[:,1] = .10-.05*idx
    d = p.passage(idx,x,pose)
    np.testing.assert_allclose(d['lesson'],[0,.074,.16])
    assert p.passage(idx[1:],x[1:],pose[1:])['reason']=='support'
    x[-1,4] = -1.
    assert p.passage(idx,x,pose)['reason']=='velocity'
    x[-1,4] = -3.
    x[:,2] = .080
    assert p.passage(idx,x,pose)['reason']=='clearance'


def test_no_lesson_for_award_or_departure():
    assert p.observe([],False,True,None,None)=={'reason':'award'}
    class Arm:
        def pose(self,q):
            return np.tile([0.,0.,0.,0.,1.,0.],(len(q),1))
    ticks = [dict(x=[0.,.1-.05*j,.16,0.,-3.,0.],q=[]) for j in range(6)]
    r = p.observe(ticks,True,False,Arm(),np.zeros(3))
    assert 'lesson' not in r and r['reason']=='departure'


def test_feedback_report():
    d = p.report()
    assert p._read(p.ROOT/'results.json')==d
    assert d['advance'] and d['scores']['clamp']['methods']['clear']['false']==1
