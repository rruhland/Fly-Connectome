"""Table desk registration on synthetic images. No camera or motor transport."""
import cv2
import numpy as np
import pytest

from scripts.bouncing.registration_audit import change,turn
from scripts.bouncing.registration_controls import held
from scripts.bouncing.scene_score import background
from scripts.continual.bounce_guide import preview_ring
from scripts.continual.bounce_perspective import Relight
from scripts.continual.bounce_scene import normalize,local_map


def test_perspective_normalizes_ellipse_radius_and_guide_at_their_own_depth():
    h = turn(4.,[-60.,23.],1.,450.)
    ball = (325.,145.,23.)
    blade = np.array([445.,350.])
    ellipse = np.diag([84.**2,17.**2])
    raw = normalize(h,ball,blade,ellipse)
    restored = normalize(np.linalg.inv(h),*raw)
    for expected,actual in zip((ball,blade,ellipse),restored,strict=True):
        np.testing.assert_allclose(expected,actual,atol=1.e-7)
    marks = dict(scene=1,transform=np.linalg.inv(h))
    ring = (1,ball,False)
    assert preview_ring(ring,marks,(480,640,3))==tuple(round(x) for x in raw[0])
    assert preview_ring(ring,dict(marks,scene=2),(480,640,3)) is None
    assert preview_ring(ring,dict(marks,transform=np.zeros((3,3))),(480,640,3)) is None
    with pytest.raises(ValueError):
        local_map(np.zeros((3,3)),blade)
    assert normalize(h,None,None,None)==(None,None,None)


def test_projective_fit_needs_no_camera_parameters_and_preserves_raw_marks():
    image = background(10000)
    tracker = Relight()
    tracker.locate(image)
    tilted,truth = change(image,2.,[50.,-15.],1.,.57,1.1,3.,480.)
    src = (np.array([350.,160.,20.]),np.array([450.,390.]),np.diag([76.**2,20.**2]))
    raw = normalize(truth,*src)
    pixels = tilted.copy()
    blade = raw[1].copy()
    result = tracker.observe(tilted,*raw)
    assert result["scene"]==1 and result["transform"].shape==(3,3)
    np.testing.assert_allclose(result["blade"],src[1],atol=3.)
    np.testing.assert_allclose(result["ball"],src[0],atol=3.)
    np.testing.assert_array_equal(tilted,pixels)
    np.testing.assert_array_equal(raw[1],blade)
    np.testing.assert_array_equal(tracker.locate(image),np.eye(2,3))


def test_brightness_matching_does_not_fabricate_a_lost_scene():
    image = background(10015)
    tracker = Relight()
    tracker.locate(image)
    dim = cv2.convertScaleAbs(image,alpha=.45,beta=4.)
    np.testing.assert_array_equal(tracker.locate(dim),np.eye(2,3))
    for _ in range(2):
        row = tracker.observe(np.zeros_like(dim),[350,270,23],None,None)
        assert row["ball"] is None and row["transform"] is None and row["scene"]==1
    tracker.locate(np.zeros_like(dim))
    assert tracker.generation==2
    tracker.locate(image)
    assert tracker.generation==3


@pytest.mark.parametrize("scenario",["turn","near","cover","screen"])
def test_moving_camera_does_not_release_a_stationary_ball(scenario):
    result = held(138606,scenario)
    assert result["relative"]==("reacquire" if scenario=="cover" else "held")
