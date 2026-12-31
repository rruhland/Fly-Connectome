import numpy as np
import pytest

from scripts.continual import field_court as c, field_court_score as score


@pytest.fixture(scope="module")
def sample():
    return score.recording_set()[:4]


def test_old_native_records(sample):
    p,u,q,h = sample
    check = score.compare(p,u,q,h)
    assert check["accepted"]==446 and check["recorded_reads"]==5664


def test_speed_and_direction(sample):
    p,u,_,_ = sample
    assert score.signed_check(p,u)["max_counts"]<1e-9
    assert score.speed_check(p,u)["hits"]==579


def test_branch_independence(sample):
    p,u,*_ = sample
    old = c.Court(p[:3])
    twin = old.fork()
    dense = old.advance(u[:3],dense=True)
    prefix = twin.advance(u[:3,:11],dense=True)
    child = twin.fork([2,2])
    np.testing.assert_array_equal(prefix,dense[:,:11])
    a = u[[2,2],11:].copy()
    a[1] = 0
    diff = child.advance(a,dense=True)
    tail = twin.advance(u[:3,11:],dense=True)
    np.testing.assert_array_equal(tail,dense[:,11:])
    np.testing.assert_array_equal(diff[0],tail[2])
    assert np.max(np.abs(diff[1,:,:,c.Q]-diff[0,:,:,c.Q]))>1.


def test_sampling(sample):
    p,u,*_ = sample
    full = c.Court(p[:2]).advance(u[:2],dense=True)
    b = c.Court(p[:2])
    pieces = np.stack([b.step(now) for now in u[:2].transpose(1,0,2)],axis=1)
    np.testing.assert_array_equal(full[:,:,-1,:c.LIFT],pieces[:,:,:c.LIFT])
    np.testing.assert_array_equal(full[:,:,:,c.LIFT:c.APPARENT+1].sum(2),
                                  pieces[:,:,c.LIFT:c.APPARENT+1])
    assert (np.diff(full[:,:,:,c.TIME].reshape(2,-1),axis=1)>0).all()


def test_stationary(sample):
    p = c.stationary(sample[0][0],(0.,0.,.20),tilt=0)
    world = c.Court(p)
    assert np.linalg.norm(world.start[0,c.NORMAL]-[0,0,1])<5.e-4
    a = world.advance(np.zeros((1,24,5)),dense=True)
    np.testing.assert_allclose(a[0,0,0,c.NORMAL],world.start[0,c.NORMAL],atol=1e-12)
    np.testing.assert_allclose(a[:,:,:,c.FACE],0.,atol=1e-12)
    np.testing.assert_allclose(a[:,:,:,c.Q],0.,atol=1e-10)
    t = c.contacts(a)
    assert len(t)>=2 and t[0,3]==pytest.approx(.18833333333333332,abs=.002)
    assert np.abs(t[:,0]).max()<1e-9 and t[0,6]==p[109]


def test_miss_does_not_freeze_arm(sample):
    p = c.stationary(sample[0][0],(.11,0.,.20))
    u = np.zeros((1,31,5))
    u[:,7:,2] = -8.
    a = c.Court(p).advance(u,dense=True)[0]
    assert len(c.contacts(a))==0 and not a[6,-1,c.LIVE]
    assert a[10,-1,3]<a[7,-1,3]-2.


def test_pulse_residual(sample):
    p = c.stationary(sample[0][0],(0,0,.2))
    a = np.zeros((1,30,5))
    a[0,:2,1] = -7
    d = c.Court(p).advance(a,dense=True)
    # Same target during these intervals. The body continues settling.
    assert abs(d[0,4,-1,2]-d[0,3,-1,2])>.05
    assert abs(d[0,-1,-1,2])<1.e-8


@pytest.mark.parametrize("field,value",[(62,0.),(109,1.),(128,0.),(58,-.03),(5,np.nan),(141,-1.)])
def test_bad_simulator_arguments(sample,field,value):
    raw = sample[0][:1].copy()
    raw[0,field] = value
    with pytest.raises(ValueError):
        c.Court(raw)


def test_invalid_batch(sample):
    p,u,*_ = sample
    world = c.Court(p[:1])
    with pytest.raises(ValueError):
        world.fork([])
    with pytest.raises(ValueError):
        world.advance(u[:2])
    with pytest.raises(ValueError):
        world.step([u[0,0,:4]])
    with pytest.raises(ValueError):
        world.step(np.full((1,5),np.nan))
