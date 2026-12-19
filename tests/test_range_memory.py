import numpy as np
import pytest
from scripts.continual import range_memory as optics, late_range as late
from scripts.continual import ready_set as ready, first_stereo as stereo


@pytest.mark.parametrize('role',optics.ROLES)
def test_range_stops_on_stereo_and_missing(role):
    eye = np.array([1.,2.,.1])
    p = np.array([.2,.1,1.])
    for mode,x in [('both',p),('missing',None)]:
        read = optics.Range(role)
        assert read.read(0.,'outside',p,eye) is p
        assert read.read(.03,mode,x,eye) is x
        assert read.read(.06,'outside',p,eye) is p
        assert not read.active


def test_projection_removes_pure_depth_variation():
    p = np.array([.3,.2,1.2])
    eye = np.array([-.6,.5,.4])
    read = optics.Range('project')
    for i in range(5):
        t = i/30.
        actual = p+optics.G*t*t
        point = eye+(actual-eye)*(1+.01*i)
        np.testing.assert_allclose(read.read(t,'outside',point,eye),actual,atol=1.e-12)
    with pytest.raises(ValueError):
        optics.Range('project').read(0,'outside',eye,eye)


def test_partial_start_and_vertical_velocity():
    a = late.Read('moving')
    eye = np.array([1.,-.5,.1])
    first = np.array([.1,.1,1.])
    assert a.read(.0,'missing',None,eye) is None
    assert a.read(.033,'outside',first,eye) is first
    for i in range(1,5):
        t = i/30
        actual = first+np.array([0,0,-.3])*t+optics.G*t*t
        q = a.read(.033+t,'outside',eye+1.03*(actual-eye),eye)
        np.testing.assert_allclose(q,actual,atol=2.e-5)
    assert a.read(.19,'both',first,eye) is first
    assert not a.active


def test_ready_intersection_and_conflict():
    limits = np.array([[1.,1.],[-4.,-4.],[4.,4.]])
    m = ready.Memory(limits)
    m.write(np.array([1.,-1.]),1)
    m.write(np.array([2.,-2.]),1)
    np.testing.assert_allclose(m.read(),[1.5,-1.5])
    assert m.gap(m.read(),np.array([[1.,-1.]]),1)<0
    m.write(np.array([-3.,3.]),1)
    np.testing.assert_allclose(m.read(),[-.5,.5])
    assert m.gap(m.read(),np.array([[2.,-2.]]),1)>0
    with pytest.raises(ValueError):
        m.write(np.zeros(2),-1)


def test_public_credit_before_ready_write():
    m = ready.Memory(np.array([[1.],[-3.],[3.]]))
    case = dict(decision=4,credit=1,first=2,end=5,waiting=np.zeros(1),early=np.zeros(1),
                initial=np.zeros(1),goal=np.ones(1),won=True)
    first = ready.score(case,None,m,m,m)
    later = ready.score(case,None,m,m,m)
    assert first['gaps']['online']>0 and later['gaps']['online']<0


def test_future_packets_cannot_validate_initial_action():
    modes = {6:'missing_wrist',8:'both',10:'both',12:'both'}
    assert not stereo.screen(modes,10)['early_stereo']
    assert not stereo.screen(modes,None)['early_stereo']
    assert stereo.screen(modes,12)['early_stereo']
    assert not stereo.screen({8:'both',10:'both'},10)['early_stereo']


def test_duplicate_blocks_before_control_read(monkeypatch,tmp_path):
    (tmp_path/'frames.json').write_text('[]')
    monkeypatch.setattr(stereo.content,'stamps',lambda *args:[(1,2),(1,3)])
    assert stereo.check(tmp_path,'online',2000000,0.)['blocked']=='duplicate_image'
