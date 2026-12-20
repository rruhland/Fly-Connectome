import numpy as np
import pytest
from scripts.continual import middle_wrist as center,visible_gap as job,visible_returns


def test_interpolation_only_with_all_three_rays():
    a = np.array([[0.,0.,0.],[0.,0.,1.]])
    b = np.array([[1.,0.,1.],[-1.,0.,0.]])
    np.testing.assert_allclose(center.pair(a,b,a),[0.,0.,1.])
    assert center.pair(a,b,None) is None
    assert center.pair(None,b,a) is None
    assert center.pair(a,None,a) is None


@pytest.mark.parametrize('role',job.ROLES)
def test_depth_change_and_acquisition(role):
    c = job.Clock(visible_returns.Flight(),role)
    x = lambda z,m: np.r_[0.,0.,z,0.,0.,0.,m]
    for t in (3,5,7):
        assert c.update(t,x(1.,1),0.) is None
    for t in (9,11):
        assert c.update(t,x(1.-4.905*((t-9)/60)**2,0),0.) is None
    value = c.update(13,x(1.-4.905*(4/60)**2,0),0.)
    assert value[0]==pytest.approx(7+60*np.sqrt(2/9.81))
    for t in (15,17):
        assert c.update(t,x(1.,1),0.) is None
    assert (c.update(19,x(1.,1),0.) is None)==(role=='keep')
    assert c.update(21,x(1.,0),0.) is None
    with pytest.raises(ValueError):
        c.update(23,x(1.,2),0.)


def test_missing_after_fresh_single_view_still_latches():
    calls = []
    def motor(packet,q):
        calls.append(packet)
        return np.zeros(5)
    arm = center.wrist.Earlier(motor)
    mono = np.r_[np.ones(3),np.zeros(3),1.]
    for t in range(17):
        packet = mono if t in (4,6,8,10,14,16) else None
        arm.step(packet,np.zeros(5))
    assert arm.stop==12
    assert sum(p is not None for p in calls)==4
