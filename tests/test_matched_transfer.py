import numpy as np

from scripts.continual.matched_transfer import matched_prior


def test_matches_joint_design_trace_without_using_target_energy():
    rows = np.arange(1., 28.).reshape(3, 3, 3)
    rows[:, 0, :-1] = 0.
    history = rows[..., :, None] * rows[..., None, :]
    weights = np.array([0.1, 0.4, 0.8])
    prior = matched_prior(history, weights)
    selected = np.einsum('i,ijkl->jkl', weights, history)
    np.testing.assert_allclose(np.trace(prior[:, :-1, :-1], axis1=-2, axis2=-1),
                               np.trace(selected[:, :-1, :-1], axis1=-2, axis2=-1))
    np.testing.assert_array_equal(prior[0], np.zeros((3, 3)))
    pooled = history.sum(axis=0)
    for joint in (1, 2):
        np.testing.assert_allclose(prior[joint], pooled[joint] * prior[joint, 0, 0] / pooled[joint, 0, 0])


def test_equal_selection_reproduces_uniform_prior():
    rows = np.arange(1., 28.).reshape(3, 3, 3)
    history = rows[..., :, None] * rows[..., None, :]
    prior = matched_prior(history, np.full(3, 0.5))
    np.testing.assert_allclose(prior, 0.5 * history.sum(axis=0))
