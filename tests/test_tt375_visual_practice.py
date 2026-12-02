import numpy as np

from scripts.experimental import tt375_visual_practice as t


def test_relative_geometry_uses_public_own_kinematics_and_varies_actual_goals():
    class PublicOwn:
        def pose(self,q,*,jacobian=False):
            return np.array([-.25,-1.5,1.0]),np.array([0.,1.,0.]),np.eye(3,5),np.zeros((3,5))
    fit=[-.38,-.78,.99,-.22,-3.1,1.08]
    base=np.zeros((36,6));ref=np.zeros(6)
    a,notes=t.geometry(PublicOwn(),fit,base,ref,dict(pace_offset_clocks=2.,center_scale=1.,drive_displacement_m=.05))
    assert a.shape==base.shape and not np.array_equal(a,base)
    assert notes['predicted_in_plane_offset_m'][0]<0
    assert np.max(abs(a[:,1]))>0 and np.all(a[:,5]==0)


def test_source_is_actual_touched_then_measured_by_stock_selected_camera():
    r=t._read(t.stereo.BASE)
    assert r['original_search_camera_match'] and r['original_search_q_match']
    assert r['raw']['same_events_placements_score']
    assert r['selected_observer']['outbound'][1]<-2.7


def test_all_actual_training_attempts_spelled_out_and_no_unearned_held_motion():
    u=t._read(t.RESULT)
    assert u['finished'] and not u['next_population'] and u['new_paid_readonly_shape'] is None
    assert u['protocol_sha256']==t._hash(t.PLAN)
    assert len(u['executed_exploration'])==4
    assert not any(w['own_pay'] or w['answered'] or w['public']['observed_deflection'] for w in u['executed_exploration'])
    d=t._read(t.ROOT/'cross-axis-audit.json')
    assert len(d['rows'])==5 and len({r['actual_native_before_arm'] for r in d['rows']})==1
    base,*after=d['rows']
    assert all(abs(a['gap_vector_m'][0])<abs(base['gap_vector_m'][0]) for a in after)
    assert all(a['gap_vector_m'][2]>base['gap_vector_m'][2]+.10 for a in after)
    assert all(a['nonidentical_actual_commands']>=30 for a in after)
    assert sum(a['CAD']['samples'] for a in d['rows'])==1567
