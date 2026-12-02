import numpy as np
import pytest

from scripts.experimental import tt357_pitch_learning as t


def test_transverse_pitch_preserves_lateral_component_and_unit_norm():
    n=np.array([.15,.8,.58]);n/=np.linalg.norm(n)
    raised=t.rotate_pitch(n,.15);lowered=t.rotate_pitch(n,-.15)
    assert raised[0]==lowered[0]==n[0]
    assert np.linalg.norm(raised)==pytest.approx(1.) and np.linalg.norm(lowered)==pytest.approx(1.)
    assert lowered[2]<n[2]<raised[2]


def test_observed_paid_goal_uses_distinct_public_release_streams():
    p=t._read(t.PLAN);recorded=t._read(t.CAMERA)
    g=p['earned_target']
    assert len({r['source'] for r in g['five_ranked_paid_sources']})==5
    assert all(r['source']!=p['id'] for r in g['five_ranked_paid_sources'])
    assert p['signed_probe_pitch_rad']==-t.PITCH_STEP
    b=recorded['original_prefix_parity']
    assert b['q_exact']==b['optical_availability_match']==b['expected_prefix_clocks']==1596
    assert b['both_available']==b['exact_optical_vectors']==1456 and b['raw_native_events_equal']
    assert p['baseline_public_optical_outgoing']==recorded['public_departure']


def test_zero_target_is_the_exact_unchanged_controller_goal():
    o=t._read(t.PLAN)['original_goal']
    assert t.goal(None,o,None,0.) is o


def test_real_visible_probe_does_not_authorize_an_unhelpful_update():
    zero=t._read(t.ROOT/'zero-actual.json')
    prog=t._read(t.ROOT/'probe-actual.json')
    result=t._read(t.ROOT/'update-fit.json')
    camera=t._read(t.ROOT/'probe-camera.json.gz')
    assert zero['zero_exact']
    assert zero['actual']['initial_native_sha256']==prog['actual']['initial_native_sha256']
    assert zero['actual']['actions_after_shared_prefix']!=prog['actual']['actions_after_shared_prefix']
    assert camera['original_prefix_parity']['exact_optical_vectors']==1456
    assert result['max_separated_axis_mps']>.39 and result['public_attained_pitch_delta_rad']<-.05
    assert result['predicted_residual_reduction_mps']<t.MIN_USEFUL_CHANGE
    assert result['accepted_signed_pitch_rad'] is None and not (t.ROOT/'update-actual.json').exists()
    assert zero['actual']['paid'] is None and prog['actual']['paid'] is None
