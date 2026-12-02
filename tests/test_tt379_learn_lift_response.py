import numpy as np

from scripts.experimental import tt379_learn_lift_response as experiment
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_request_is_integrated_through_same_stock_limiter():
    goals=np.array([[1.,-1.],[1.,-1.],[.16,-.16]])
    u,ref=experiment.integrate(goals,np.array([0.,0.]),np.array([.1,.1]),(np.array([-2,-2]),np.array([2,2])))
    assert np.allclose(u,[[.8,-.8],[.8,-.8],[0.,0.]])
    assert np.allclose(ref[2],[.16,-.16])


def test_sign_and_radius_are_from_observable_body_and_ball():
    clocks=np.arange(3)
    body=np.zeros((3,3)); body[:,1]=[0,.01,.02]
    normal=np.broadcast_to([0.,1.,0.], (3,3))
    ball=np.array([[.03,.09,.02],[.03,.05,.02],[.03,.01,.02]])
    cross=experiment.signed_cross(body,normal,ball,clocks)
    assert cross['bracket_clocks']==[1,2]
    assert np.isclose(cross['clock'],1.4)
    assert np.isclose(cross['radius_m'],np.hypot(.03,.02))
    assert np.isclose(cross['speed_mps'],.60)
    assert experiment.signed_cross(body,normal,ball[::-1],clocks) is None


def test_fixed_search_refuses_actual_loss_of_normal_speed():
    clocks=np.arange(4)
    old=np.zeros((4,3)); old[:,1]=[0,.01,.02,.03]
    normal=np.broadcast_to([0.,1.,0.], (4,3))
    ball=np.array([[.08,.12,.04],[.08,.08,.04],[.08,.04,.04],[.08,0.,.04]])
    lateral=old.copy(); lateral[:,0]=.10
    lift=old.copy(); lift[:,2]=.05
    mix,_,_=experiment.choose([(old,normal),(lateral,normal),(lift,normal)],[ball,ball],clocks)
    assert mix is not None
    lift[:,1] *= .1
    lateral[:,1] *= .1
    mix,scores,_=experiment.choose([(old,normal),(lateral,normal),(lift,normal)],[ball,ball],clocks)
    assert mix is None and scores


def test_actual_one_probe_stopped_at_measured_sign_reversal():
    root=experiment.ROOT
    p=_read(root/'lift.json.gz'); r=_read(experiment.RANK); a=_read(root/'actual-lift-attribution.json')
    assert p['protocol_sha256']==r['protocol_sha256']==_hash(experiment.PLAN)
    assert p['anchor_exact_actions_through_controls']==16 and p['first_differing_tick']==1396
    assert not p['actual_touch_postgraded'] and not p['own_paid'] and not p['powered_answer']
    assert not p['cad']['penetration_samples'] and not r['actual_deflection']
    assert r['useful_independent_rank'] and r['selected_mix'] is None and not a['combined_executed']
    assert min(x['sort'][0] for x in r['learned_candidate_scores']) > max(x['radius_m'] for x in r['zero_actual_optical_geometry'])
    j=next(x for x in a['lift_request_vs_achieved'] if x['clock']==1408)
    assert j['request_FK_delta_m'][2] > .045 and j['physical_encoder_FK_delta_m'][2] < -.075
    assert a['native_reference_arithmetic']['max_reconstructed_difference_rad'] < 2.e-12
