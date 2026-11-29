import numpy as np
import pytest

from scripts.experimental import tt133_departure_calibration as trial
from scripts.experimental import tt133_departure_report as report


def test_absolute_tape_respects_stop_and_active_bounds():
    values = [[.8, .5], [.8, -.2], [.8, 0.]]
    g = trial.proposed_reference(values, 1, np.zeros(2), np.ones(2), -np.ones(2), np.ones(2))
    assert g.shape == (trial.ROLLOUT_TICKS,2)
    assert np.allclose(g[:2], [[.8,-.2], [1.,-.2]])
    assert np.allclose(g[-1], [1.,-.2])
    with pytest.raises(ValueError, match='stock slew'):
        trial.proposed_reference([[.95, 0.]], 0, np.zeros(2), np.ones(2), -np.ones(2), np.ones(2))


def test_residual_reduces_physical_contrast_error_without_reward_labels():
    rng = np.random.default_rng(57842)
    training = []
    for i in range(20):
        predicted = rng.normal(size=(2,5))
        actual = predicted * [.55, .6, .5, .9, .7] + .06
        training.append(dict(id=i,sensed={'flight': [.2, -.8, .9, 0., -4., 1.]},
                             actual=actual.tolist(), raw=[{'departure': p.tolist()} for p in predicted]))
    fit=report.calibrator(training[:-1], 'flight-only', 1.)
    r=training[-1]; y=np.array(r['actual']); old=report.pair_matrix(r)
    new=report.predict(r,'flight-only',fit)
    assert np.linalg.norm(np.diff(new-y,axis=0)) < .15 * np.linalg.norm(np.diff(old-y,axis=0))


def test_calibration_cannot_invent_an_unseen_touch():
    p={'departure': [None]*5, 'near_face': [None]*19, 'near_joint_rate': [None]*5, 'virtual_contact_radius_m': None}
    s=[0.,-.8,.9,0.,-4.,1.]
    neo=report.candidate_feature(p, s, 'contact-kinematics')
    cfg=(np.zeros(len(neo)), np.ones(len(neo)), np.zeros(5), np.ones((len(neo),5)))
    assert np.isnan(report.predict_options([p],s,'contact-kinematics',cfg)).all()


def test_declared_material_direction_ignores_abstention():
    achieved=np.array([[[0., 0., 0., 0., 0.], [.08, .15, .2, .75, .6]]])
    undefined=achieved.copy(); undefined[0,1,0]=np.nan
    s=report.stats(achieved, undefined, paired=True)
    assert s['actual_material'] == [1]*5
    assert s['material_comparable'] == [0,1,1,1,1]
    assert s['correct_sign_on_material'] == [0,1,1,1,1]
