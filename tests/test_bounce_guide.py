"""Off-device preview geometry, clutter retention and input isolation."""
import cv2
import numpy as np
import pytest

from scripts.bouncing.guide_score import place
from scripts.bouncing.ready_views import PersistentStreak, Streak, draw_ring
from scripts.continual.bounce_guide import guide, preview_ring, suggested_height


def test_cadence_and_visible_margin():
    def rows(times):
        return [dict(stamp=t,fast=True) for t in times]
    assert suggested_height(rows(np.arange(10)/20))==.23
    assert suggested_height(rows([0.,.033,.066,.15,.183,.216]))==.20
    assert suggested_height(rows([0.,.05,.10]))==.20
    np.testing.assert_allclose(guide((300,370,76),.23),[300,114,20])
    assert guide((300,300,90),.23)[1]==pytest.approx(.68*90)
    assert guide((300,170,80),.20) is None


def test_overlay_reprojects_on_visible_scene_and_never_uses_old_origin():
    # Image-to-keyframe rotation, scaling and translation.
    mat = np.array([[0.,-1.2,420.],[1.2,0.,-120.]])
    marks = dict(transform=mat,scene=3)
    shape = (480,640,3)
    ring = (3,(300.,240.,24.),False)
    assert preview_ring(ring,marks,shape)==(300,100,20)
    for state in (dict(marks,scene=4),dict(marks,transform=None),
                  dict(marks,transform=np.zeros((2,3)))):
        assert preview_ring(ring,state,shape) is None
    assert preview_ring((3,(420.,0.,24.),True),marks,shape) is None
    image = np.zeros(shape,np.uint8)
    draw_ring(image,None,marks)
    draw_ring(image,ring,dict(marks,scene=4))
    assert not image.any()
    draw_ring(image,ring,marks)
    assert image[100,320].any() and not image[100,300].any()
    ready = np.zeros_like(image)
    draw_ring(ready,(3,ring[1],True),marks)
    assert ready.any() and not np.array_equal(ready,image)


def test_jump_to_small_spot_does_not_steal_the_next_streak():
    first = np.zeros((480,640,3),np.uint8)
    cv2.circle(first,(320,145),21,(27,132,240),-1)
    spot = np.zeros_like(first)
    cv2.circle(spot,(485,356),11,(34,124,218),-1)
    fall = spot.copy()
    cv2.ellipse(fall,(323,200),(21,25),0,0,360,(87,129,181),-1)
    original,track = Streak(),PersistentStreak()
    for tracker in original,track:
        tracker.locate(1.,first)
    assert original.locate(1.05,spot)[0]>450
    assert original.locate(1.10,fall)[0]>450
    assert track.locate(1.05,spot) is None
    np.testing.assert_allclose(track.locate(1.10,fall)[:2],[323,200],atol=1.)
    assert track.locate(1.12,spot)[0]>450


def test_simulated_placement_applies_once_before_observation():
    from types import SimpleNamespace
    seen = []
    def capture(t,w):
        seen.append(w.ball.copy())
    cam = SimpleNamespace(capture=capture,origin=[300,370],scale=1000.,
                          reference=(300,370,76))
    world = SimpleNamespace(ball=np.array([.002,.008,.235+.026]))
    place(cam,"aim",offsets={},heights=dict(aim=.23),spread=.015)
    cam.capture(0.,world)
    world.ball[2] -= .012
    cam.capture(.01,world)
    np.testing.assert_allclose(seen,[[.002,.008,.271],[.002,.008,.259]])
    assert cam.capture is capture
