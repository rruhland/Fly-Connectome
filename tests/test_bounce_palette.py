"""No device access. Exercise paired appearance selection and ordinary Ready timing."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.bouncing.desk import DeskFrames
from scripts.bouncing.palette_audit import trials
from scripts.bouncing.palette_score import COLORS
from scripts.continual.bounce_palette import Palette,aligned,label,match,spots
from scripts.continual.bounce_scene import normalize


@pytest.mark.parametrize("tone",list(COLORS))
@pytest.mark.parametrize("brightness",[.49,1.])
def test_ball_pixels_and_streak_share_a_color_without_using_a_known_mask(tone,brightness):
    frame = np.full((480,640,3),60,np.uint8)
    cv2.circle(frame,(310,130),21,COLORS[tone],-1)
    frame = np.uint8(frame*brightness)
    before = frame.copy()
    seed, = spots(frame)
    np.testing.assert_array_equal(frame,before)
    np.testing.assert_allclose(seed[:3],[310.,130.,21.],atol=1.6)
    assert label((seed,seed))==tone.title()
    streak = np.full_like(frame,60)
    cv2.ellipse(streak,(312,177),(21,42),3.,0,360,COLORS[tone],-1)
    at = match(spots(streak),seed)
    np.testing.assert_allclose(at,[312.,177.,seed[2]],atol=1.)
    assert match([seed,seed],seed) is None
    assert not spots(np.zeros_like(streak))


def sample():
    return SimpleNamespace(blade=(405,375,82),anchor=None,rest=None,released=False)


def test_pair_cannot_override_an_orange_hold_or_be_formed_from_different_colors():
    state = Palette()
    track = sample()
    green = (414.,168.,22.,59,1.1)
    wrist = (293.,110.,31.,64,1.02)
    white = (*wrist[:3],-1,1.)
    orange = ([401.,160.,22.],None)
    empty = (None,None)
    assert state.select(.1,track,[green],[wrist],orange)==orange
    assert state.select(.2,track,[green],[white],empty)==empty
    assert state.select(.3,track,[green],[wrist,wrist],empty)==empty
    assert state.pair is None
    track.anchor = (0.,405.,170.)
    assert state.select(.4,track,[green],[wrist],empty)==empty
    track.anchor = None
    assert state.select(.5,track,[green],[wrist],empty)==(green[:3],wrist[:3])
    assert state.select(.6,track,[],[],orange)==empty
    assert state.select(.9,track,[],[],orange)==orange
    assert state.pair is None


def test_held_projection_needs_the_other_view_until_release_then_keeps_identity():
    state = Palette()
    track = sample()
    table = (405.,160.,22.,-1,1.)
    wrist = (330.,120.,27.,-1,1.)
    empty = None,None
    state.select(.1,track,[table],[wrist],empty)
    track.rest = (.1,*table[:3],375.,wrist[:3])
    moved = (405.,181.,22.,-1,1.)
    assert state.select(.15,track,[moved],[wrist],empty)[0] is None
    assert state.select(.16,track,[moved],[],empty)[0] is None
    assert state.select(.17,track,[moved],[(330.,150.,26.,-1,1.)],empty)[0]==moved[:3]
    track.released = True
    assert state.select(.62,track,[moved],[],empty)==(moved[:3],None)
    assert state.select(.66,track,[],[],(moved[:3],None))==empty


def test_registration_and_wrist_completion_control_the_selected_pair():
    h = np.array([[1.,0.,80.],[0.,1.,15.],[.0001,0.,1.]])
    point = (405.,160.,22.,66,1.05)
    raw = (*normalize(np.linalg.inv(h),point[:3],None,None)[0],*point[3:])
    np.testing.assert_allclose(aligned([raw],h)[0],point)
    assert not aligned([raw],None)
    frames = DeskFrames((405.,375.,82.),0.)
    frames.use_pause()
    table = dict(stamp=.2,mode="auto",fast=True,spots=[raw],ball=None,
                 registered=dict(transform=h,ball=None,blade=(405.,375.),scene=1))
    arm = dict(stamp=.202,mode="auto",fast=True,processed=.22,spots=[point],ball=None)
    data = dict(arm=[arm],table=[table])
    assert list(frames.take(data,.21))[0][-1]==(None,None)
    data["table"].append(dict(table,stamp=.236))
    a,b = list(frames.take(data,.241))[0][-1]
    np.testing.assert_allclose(a,point[:3])
    assert b==point[:3] and frames.wrist_times==[None,[.202,.22]]


@pytest.mark.parametrize("scenario",["alone","glare","different","turn","lower","wrist","fall"])
def test_paired_pixels_and_one_camera_motion(scenario):
    color,status = trials(142200,scenario)
    assert color=="green"
    assert status=={"fall":"before","different":"unseen","alone":"unseen"}.get(scenario,"held")


def test_preview_uses_the_selected_pair_and_never_paints_on_the_sensor_buffer():
    from collections import deque
    from threading import Event
    from scripts.bouncing.ready_views import Views
    views = Views.__new__(Views)
    views.desk = views.orange = True
    views.remote = views.fast = False
    views.closed = Event()
    views.rows = [deque(),deque()]
    views.previews = [None,None]
    views.drop_ring = None
    image = np.full((480,640,3),65,np.uint8)
    cv2.circle(image,(330,125),21,COLORS["green"],-1)
    cv2.ellipse(image,(330,350),(85,21),0.,0.,360.,(21,29,170),-1)
    before = image.copy()
    views.colors = (spots(image)[0],)*2
    class Camera:
        def frame(self,*args):
            views.closed.set()
            return dict(image=image,stamp=1.,mode="auto",fast=False,fps=30.)
    views.cameras = [Camera(),Camera()]
    for index in range(2):
        views.closed.clear()
        views.poll(index)
        assert " Ball" in views.previews[index][2]
        assert views.rows[index][0]["spots"]==[views.colors[index]]
        assert views.rows[index][0]["ball"] is None
        np.testing.assert_array_equal(before,image)
