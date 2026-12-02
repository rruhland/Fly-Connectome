import numpy as np
import pytest

from scripts.experimental import tt359_drive_capacity as capacity, tt359_normal_drive as probe


def test_public_carry_prior_matches_distance_to_plane_for_no_drag():
    start=np.array([.1,-1.55,1.05]);velocity=np.array([-.2,2.2,2.7]);gravity=9.81;height=.766
    want=(velocity[2]+np.sqrt(velocity[2]**2+2*gravity*(start[2]-height)))/gravity
    mark=capacity.landing(start,velocity,0.,gravity,height)
    assert mark['flight_until_plane_s']==pytest.approx(want)
    assert mark['landing_y_m']==pytest.approx(start[1]+want*velocity[1])


def test_pitch_carry_improves_without_reaching_net_in_bound():
    data=capacity._read(capacity.RESULT)
    t=data['opposite_pitch_carry'];d=[v['measured_arc_parameters']['landing_y_m'] for v in t]
    assert np.all(np.diff(d)>0)
    assert t[-1]['optimistic_no_horizontal_drag']['landing_y_m']<0
    pull=data['capacity'][0]
    assert pull['h']==7 and pull['authority']['feasible']
    assert pull['nonlinear_static_geometry']['normal_speed_mps']>data['attained_fault']['normal_speed']+.30
    assert all(x['prior_optical_difference_m'] is None for x in data['capacity'][1:])


def test_drive_receipt_keeps_the_already_sealed_pose_and_reference():
    p=capacity._read(probe.PLAN);doc=capacity._read(capacity.ROOT/'probe-actual.json')
    old=capacity._read(probe.PITCH.PLAN)['original_goal'];new=doc['requested']
    assert old['h']==new['h'] and old['requested_q']==new['requested_q']
    assert new['requested_joints_dq']!=old['requested_joints_dq']
    assert doc['same_native_prefix'] and new['normal_requested_projection_mps']>.20
    assert doc['protocol_sha256']==capacity._hash(probe.PLAN)


def test_actual_drive_insufficient_for_an_independent_learned_axis():
    f=capacity._read(capacity.ROOT/'two-axis-fit.json')
    raw=capacity._read(capacity.ROOT/'probe-camera.json.gz')
    a=capacity._read(capacity.ROOT/'rate-audit.json')
    assert raw['original_prefix_parity']['exact_optical_vectors']==1456
    assert f['accepted_update'] is None and not (capacity.ROOT/'update-actual.json').exists()
    assert f['camera_interval_gap_mps']>.10 and f['second_axis_orthogonal_optical_mps']<.18
    assert .05<f['actual_public_normal_change_mps']<.12
    assert a['delta']['requested']['world_y_mps']>a['delta']['factual_commands_model']['world_y_mps']
    assert .03<a['delta']['actual_touch_surface']['world_y_mps']<.05
    assert all(x['command_cap_by_axis'][0]==4 for x in a['measures'])
