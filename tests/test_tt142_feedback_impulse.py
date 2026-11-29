import numpy as np

from scripts.experimental import tt142_feedback_impulse as study


def test_incoming_frame_is_right_handed_and_relative():
    ray = np.array([.7, -2.4, .2])
    f = study.frame(ray)
    np.testing.assert_allclose(f@f.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(f) > .999
    assert f[1]@ray < 0
    np.testing.assert_array_equal(f[2], [0., 0., 1.])


def test_exact_actuation_contrasts_did_not_support_shared_direction():
    plan, result = map(study._read, (study.PLAN, study.OUT))
    assert result['protocol'] == study._hash(study.PLAN)
    assert [row['case'] for row in result['rows']] == plan['pairs']
    assert result['physical_replay_controls'] == 692
    assert result['common_phase_bins'] == 5
    assert all(x['optical_actual_cosine'] > .98 for x in result['rows'])
    assert result['pair_delta_cos'] < plan['min_impulse_cos']
    assert result['pair_collision_velocity_change_cos'] < 0
    assert result['motor_field_cos'] < plan['min_path_cos']
    assert not result['advances']
