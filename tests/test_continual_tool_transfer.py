import numpy as np
import pytest
from scripts.continual import (async_views,bounce_table,contact_support,effect_mount,
                               issued_action,one_contact,rally_distribution,snapshot_replay)


def test_crossing_rays_reject_skew_and_behind():
    a = np.array([[0.,0.,0.],[1.,0.,0.]])
    b = np.array([[2.,-1.,0.],[0.,1.,0.]])
    np.testing.assert_allclose(async_views.intersect(a,b),[2.,0.,0.])
    b[0,2] = .01
    assert async_views.intersect(a,b) is None
    b[0] = [-2.,-1.,0.]
    assert async_views.intersect(a,b) is None


def test_contact_angle_with_both_signs_and_no_change():
    arm = snapshot_replay.restore().arm
    q = np.zeros(5)
    for degrees in (-6.,4.):
        other = q.copy()
        other[4] = np.deg2rad(degrees)
        departure = arm.pose(other)[0,3:]*2
        departure[2] *= -1
        assert effect_mount.mismatch(arm,q,np.zeros(3),departure)==pytest.approx(degrees)
    assert effect_mount.mismatch(arm,q,np.zeros(3),np.zeros(3)) is None


def test_online_update_keeps_pending_reference_and_inverse():
    a,p = effect_mount.attach(False,one_contact.Apply)
    q = np.zeros(5)
    for _ in range(8):
        a.step(None,q)
    assert p.signal is None
    p.update((7.,np.zeros(2),np.array([0.,0.,-1.])))
    assert p.signal is None
    p.ref = np.full(5,.01)
    before = p.model.gram.copy()
    p.update((30.,np.zeros(2),np.array([0.,0.,-1.])))
    assert p.signal['degrees'] is not None
    np.testing.assert_array_equal(p.ref,np.full(5,.01))
    np.testing.assert_array_equal(p.model.gram,before)
    first = p.signal
    p.tick = 31
    p.update((55.,np.zeros(2),np.array([.2,0.,-1.])))
    assert p.signal is first


def test_truth_only_affects_privileged_control():
    assert bounce_table.angles(-3.,0.)[:-1]==bounce_table.angles(-3.,.11)[:-1]
    assert bounce_table.angles(0.,.11)[:-1]==[0.]*4


def test_displacement_shrinkage_and_label_control():
    with np.load('artifacts/cl166_impact_readout/observations.npz') as data:
        assert .85<contact_support.estimate(data)<.87
        assert contact_support.estimate(data,True)<0.


def test_rotate_either_direction_including_spin():
    v = np.array([.2,-.3,.4,-1.,-4.,3.,4.,-5.,6.])
    out = rally_distribution.stats(v)
    assert out[-1]==pytest.approx(np.sqrt(77))
    np.testing.assert_array_equal(out,rally_distribution.stats(v*rally_distribution.TURN))


def test_bus_caps_setpoint_without_sending_unquantized_references():
    b = snapshot_replay.restore(slow=True)
    origin = np.zeros(5)+.0001
    _,dest = issued_action.constrain(np.ones(5),origin,b.limits)
    ticks = dest/issued_action.pulses.PERIOD
    np.testing.assert_allclose(ticks,np.rint(ticks))
    assert np.max(abs(origin-dest))<=8*issued_action.pulses.PERIOD
    with pytest.raises(ValueError):
        issued_action.constrain(origin*np.nan,origin,b.limits)
    bus = issued_action.Limited(b,True)
    for k in range(4):
        u = bus.step(None,origin)
        np.testing.assert_array_equal(u,bus.player.model.recent[-1][3])
        if k%2:
            assert not u.any()


def test_local_uncertainty_preserves_start_and_long_term_file():
    from scripts.continual import local_inverse
    prior = snapshot_replay.restore().model
    for mode in local_inverse.ROLES:
        m = snapshot_replay.restore().model
        local_inverse.temporary(m,mode)
        assert m.n<prior.n
        assert np.linalg.norm(m.gram)<np.linalg.norm(prior.gram)
        np.testing.assert_allclose(np.linalg.solve(m.gram,m.target[...,None]),
                                   np.linalg.solve(prior.gram,prior.target[...,None]),atol=1.e-12)
    np.testing.assert_array_equal(prior.gram,snapshot_replay.restore().model.gram)
