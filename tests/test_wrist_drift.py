import numpy as np
from scripts.continual import wrist_drift as drift


def test_sign_and_causality():
    true = drift.turn([.1, -.2])
    delta = np.array([.02, -.01])
    wrong = drift.turn(delta) @ true
    point = np.array([0., 0., .65])
    eye = np.array([.15, 0., 0.])
    outer = np.stack([np.zeros(3), [0., 0., 1.]])
    local = true @ (point-eye)/np.linalg.norm(point-eye)
    args = (1, outer, point, 1, eye, wrong, local)
    memory = drift.Drift()
    first = memory.observe(*args)
    fixed = drift.Drift(0).observe(*args)
    assert first[1:] == fixed[1:]
    np.testing.assert_allclose(first[0], fixed[0])
    np.testing.assert_allclose(memory.estimate(), delta, atol=.0003)
    second = memory.observe(*args)
    assert second[2]
    assert np.linalg.norm(second[0]-point) < .0005


def test_bracket_changes_and_missing():
    mem = drift.Drift()
    eye = np.ones(3)
    ray = np.array([0., 0., 1.])
    for i in (1, 3, 5):
        mem.observe(i-1, None, None, i, eye, np.eye(3), ray if i==1 else None)
        assert (mem.previous is None) == (i!=1)
    assert len(mem.history) == 0
    mem.observe(6, None, None, 7, eye, np.eye(3), ray)
    mem.history.append(np.array([.02, .03]))
    mem.start()
    assert mem.previous is None and len(mem.history) == 1


def test_exact_interpolation_of_rotated_rays():
    correction = drift.turn([.09, -.04])
    local = np.array([.1, .2, .97])
    rig = drift.turn([.2, -.1])
    a = drift.packet(1, np.zeros(3), np.eye(3), local)
    b = drift.packet(4, np.zeros(3), rig, local)
    bracket = drift.probe.interpolate(a, b, 2)
    expected = (2*np.eye(3)+rig.T) @ correction @ local / 3
    np.testing.assert_allclose(bracket[4:].reshape(3, 9) @ correction.ravel(), expected)


def test_selector_scores_after_emitting_and_keeps_errors_across_drops():
    from scripts.continual.ray_plane import Selector
    point = np.array([0., 0., .65])
    eye = np.array([.15, 0., 0.])
    outer = np.stack([np.zeros(3), [0., 0., 1.]])
    local = (point-eye)/np.linalg.norm(point-eye)
    error = np.array([.01, .015])
    model = Selector()
    model.model.history.append(error)
    args = (1, outer, point, 1, eye, drift.turn(error), local)
    fixed = drift.Drift(0).observe(*args)
    np.testing.assert_allclose(model.observe(*args)[0], fixed[0])
    assert model.prefer()
    model.start()
    assert model.prefer() and model.model.previous is None
    assert np.linalg.norm(model.observe(*args)[0]-point) < .0005
