import numpy as np

from scripts.experimental import tt890_contact_frame as pilot


def test_reflected_lateral_effect_uses_same_outward_coordinates():
    pose = np.array([[.02, 0., .01, .05, .99, .12], [.03, .02, .02, .05, .99, .12]])
    x = np.array([.35, -.1, 1.1, .3, -3., 1.1])
    phase = 4.4
    reflected_pose = pose * [-1., 1., 1., -1., 1., 1.]
    reflected_x = x * [-1., 1., 1., -1., 1., 1.]

    right = pilot.effect(pose, x, phase, *pilot.frame(pose, phase, 1.))
    left = pilot.effect(reflected_pose, reflected_x, phase,
                        *pilot.frame(reflected_pose, phase, -1.))

    np.testing.assert_allclose(right, left, atol=1e-12)


def test_drive_preserves_issued_control_under_recorded_feedback():
    gain = np.full((5, 15), .1)
    prior = dict(q=np.zeros(6), ref=np.zeros(6))
    current = dict(q=np.full(6, .2), ref=np.full(6, .3))
    issued = np.arange(6) / 10
    result = pilot.drive([prior, current], [issued], gain)
    state = pilot.feedback.body(current['q'], prior['q'], current['ref'])

    np.testing.assert_allclose(result[0] - gain @ state, issued[:5], atol=1e-12)
    np.testing.assert_array_equal(result[1:], 0.)
