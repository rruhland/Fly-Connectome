import cv2
import numpy as np
import pytest

from scripts.continual.bounce_survey import Lens, blade, intersect


def test_calibrate_from_positions():
    rng = np.random.default_rng(124)
    pts = rng.normal(0,.07,(45,3))
    views = []
    held = np.array([.018,.015,.19])
    observations = []
    for side in (1,-1):
        rot = cv2.Rodrigues(np.array([.25,side*.37,.03]))[0]
        lens = Lens(np.array([319.5,239.5]),rot, -rot[2],415.)
        fitted = Lens.fit(pts, lens.project(pts),(480,640,3))
        views.append(fitted)
        observations.append(lens.project(held))
    np.testing.assert_allclose(intersect(views,observations),held,atol=1.e-6)
    with pytest.raises(ValueError):
        Lens.fit(pts*0, lens.project(pts),(480,640,3))


def test_red_ellipse_rgb():
    im = np.zeros((160,200,3),np.uint8)
    assert blade(im) is None
    cv2.ellipse(im,(121,92),(40,23),27.,0.,360.,(220,20,26),-1)
    assert blade(im) == pytest.approx([121.,92.],abs=.2)
