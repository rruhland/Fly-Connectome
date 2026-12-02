import numpy as np
import pytest

from scripts.experimental import tt355_centered_departure as t


def test_moving_front_plane_radial_measurement_not_a_native_hit():
    normal=np.array([0.,1.,0.]);paddle=np.array([-.014,-1.45,.978]);ball=paddle+np.array([.03,.054,-.04])
    axial,radial=t.gap_radius(ball,paddle,normal)
    assert axial==pytest.approx(.054) and radial==pytest.approx(.05)
    part=[]
    for clock,shift in ((1.,0.),(1.016,.061)):
        center=paddle+np.array([.1*shift,.2*shift,0.]);here=ball+np.array([0.,-shift,0.])
        axial,radial=t.gap_radius(here,center,normal)
        part.append(dict(s=clock,axial_m=axial,radial_m=radial,ball=here.tolist(),center=center.tolist(),normal=normal.tolist()))
    exact=t.true_crossing(part,None)
    assert 1.<exact['front_crossing_s']<1.016
    assert not exact['censored'] and 'observed_crossing_radius_m' in exact
    assert t.true_crossing(part,dict(time=1.015))['censored']


def test_world_rate_transport_is_bounded_and_keeps_twist_when_feasible():
    linear=np.array([[1.,0.,0.,0.,0.],[0.,1.,0.,0.,0.],[0.,0.,1.,0.,0.]])
    normal=np.array([[0.,0.,0.,1.,0.],[0.,0.,0.,0.,1.],[0.,0.,0.,0.,0.]])
    rate=np.array([-1.9,.5,2.7,3.5,-1.5]);old_linear=linear@rate;old_normal=normal@rate
    np.testing.assert_allclose(t.transfer_rate(linear,normal,old_linear,old_normal,rate),rate,atol=1e-13)
    assert np.max(abs(t.transfer_rate(linear,normal,40*old_linear,20*old_normal,rate)))<=4.16


def test_only_admissible_sealed_public_targets_reach_actual_arm():
    p=t._read(t.PLAN);f=t._read(t.TARGETS);z=t._read(t.RESULT)
    assert z['protocol_sha256']==f['protocol_sha256']==t._hash(t.PLAN)
    assert z['target_sha256']==t._hash(t.TARGETS) and p['earlier_no_public_goal']==[3397]
    assert z['treated']==z['assigned']==3
    for q in z['rows']:
        goal=q['target']
        assert goal['admit'] and 6<=goal['h']<=12 and goal['positive_closure_mps']>t.MIN_CLOSURE
        assert goal['normal_deg']<t.MAX_ANGLE_DEG and goal['world_speed_error_mps']<t.MAX_SPEED_CHANGE
        out=t.ROOT/'actual'/f"{q['id']}.json"
        assert q['receipt_sha256']==t._hash(out)
        r=t._read(out)
        assert r['same_native_prefix'] and r['protocol_sha256']==t._hash(t.PLAN)
        assert r['actual']['native_audit'] and r['actual']['terminal']
        assert bool(r['actual']['powered_answer'])==q['new_outcome']['powered_answer']
