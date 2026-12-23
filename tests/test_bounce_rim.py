import cv2
import numpy as np
import pytest

from scripts.bouncing.rim_audit import render, vector
from scripts.continual.bounce_desk import blade_reference, red_face
from scripts.continual.bounce_rim import arcs, rim_face, support


@pytest.mark.parametrize("seed", range(156000, 156006))
def test_red_grip_does_not_drag_center_or_inflate_half_span(seed):
    image, target = render(seed, "grip")
    pixels = image.copy()
    blade, shape = rim_face(image)
    ref = blade_reference([dict(blade=blade, shape=shape)] * 3)
    np.testing.assert_allclose(ref, target, atol=2.)
    np.testing.assert_array_equal(image, pixels)
    old = vector(red_face(image))
    assert old is None or np.linalg.norm(old - target) > 10


@pytest.mark.parametrize("kind", ["empty_round", "empty_grip"])
def test_no_acquisition_from_isolated_clutter(kind):
    for seed in range(156000, 156008):
        frame, target = render(seed, kind)
        assert target is None
        assert rim_face(frame) == (None, None)


def test_strong_whole_ellipse_matches_original_exactly():
    frame, _ = render(156005, "plain")
    np.testing.assert_array_equal(vector(rim_face(frame)), vector(red_face(frame)))
    mask = np.zeros((240,320), np.uint8)
    cv2.ellipse(mask, (100,130), (80,28), 0, 0, 360, 1, -1)
    shape = np.diag([80.,28.]) ** 2
    assert support(mask, np.array([100.,130.]), shape) == 64
    assert support(mask, np.array([0.,130.]), shape) < 32
    assert support(mask, np.array([100.,130.]), np.zeros((2,2))) == 0
    assert not list(arcs(np.array([[[0,0]],[[5,5]],[[8,8]]], np.int32)))


def test_no_new_fit_for_a_blade_cut_off_by_the_sensor():
    frame = np.zeros((240,320,3),np.uint8)
    cv2.ellipse(frame,(311,180),(92,26),0,0,360,(17,30,174),-1)
    cv2.rectangle(frame,(260,193),(283,225),(20,33,182),-1)
    assert rim_face(frame) == (None,None)


def test_simulator_uses_injected_fit_for_reference_and_flight():
    from scripts.bouncing.exposure_score import Exposure
    from scripts.bouncing.plate_score import BODIES
    from types import SimpleNamespace

    calls = []
    def detector(image):
        calls.append(image.shape)
        return np.array([301.,303.]), np.diag([67.,19.]) ** 2

    camera = Exposure(BODIES["bright"],np.random.default_rng(717),face=detector)
    np.testing.assert_array_equal(camera.reference,[301.,303.,67.])
    world = SimpleNamespace(ball=np.array([0.,0.,.22]), blade=np.zeros(3),
                            v=np.zeros(3), events=[])
    camera.capture(.04,world)
    np.testing.assert_array_equal(camera.rows["table"][-1]["blade"],[301.,303.])
    assert calls == [(480,640,3)]*4
