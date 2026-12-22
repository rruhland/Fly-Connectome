from types import SimpleNamespace

import cv2
import numpy as np

from scripts.bouncing.appearance import Appearance
from scripts.bouncing.material_score import summary


def test_oblique_and_clipped():
    for color in ((115,115,115), (240,100,30)):
        bgr = np.zeros((288,384,3), np.uint8)
        cv2.ellipse(bgr, (300, 144), (20, 12), 0, 0, 360, color, -1)
        circle = Appearance(ellipses=True).locate(bgr)
        assert circle is not None
        assert np.linalg.norm(np.array(circle) - [300,144,np.sqrt(240)]) < 1.
        clipped = np.zeros_like(bgr)
        cv2.ellipse(clipped, (371, 144), (20,12), 0, 0, 360, color, -1)
        assert Appearance(ellipses=True).locate(clipped) is None


def test_ambiguous_blade_and_blank():
    image = np.zeros((288,384,3),np.uint8)
    cv2.circle(image,(133,110),35,(33,27,249),-1)
    assert Appearance(ellipses=True).locate(image) is None
    ref = SimpleNamespace(center=np.array([20.,20.]), radius=9, clipped=False, area=200)
    rows = [(ref, (22.,20.,9.)), (ref,None), (ref,(77.,20.,9.)), (None,None)]
    assert summary(rows) == dict(n=3, excluded=1, match=1, miss=1, far=1,
                                 matched_center_radius_mae=[2,0])
    assert summary(rows, True) == dict(n=4, false=2)


def test_recover_merged_ball_without_filling_blank_frames():
    for color in ((25,100,245), (50,228,64)):
        image = np.zeros((480,640,3), np.uint8)
        dim = tuple(int(x*.45) for x in color)
        cv2.rectangle(image, (120,160), (490,180), dim, -1)
        cv2.circle(image, (224,148), 25, color, -1)
        assert Appearance(ellipses=True).locate(image) is None
        tracker = Appearance(ellipses=True, rescue=True)
        assert np.linalg.norm(np.subtract(tracker.locate(image), [224,148,25])) < 1
        assert tracker.locate(np.zeros_like(image)) is None


def test_rescue_acquires_against_small_distractor():
    image = np.zeros((480,640,3), np.uint8)
    cv2.circle(image,(180,210),8,(50,180,60),-1)
    cv2.rectangle(image,(100,320),(510,340),(10,45,110),-1)
    cv2.circle(image,(300,310),25,(25,100,245),-1)
    assert Appearance(ellipses=True).locate(image)[0] == 180
    assert Appearance(ellipses=True,rescue=True).locate(image)[0] == 300
