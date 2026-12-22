import json
import time

import cv2
import numpy as np
import pytest

from scripts.continual.bounce_view import Rebound
from scripts.bouncing.appearance import Appearance
from scripts.bouncing.cameras import Camera, Track, save_tracks
from scripts.bouncing.optics import learned_height


def test_reflection_and_reset():
    view = Rebound()
    for i in range(28):
        t = i/30
        h = .5*9.81*t*(.4-t) if t < .4 else (t-.4)*(2.5-4.905*(t-.4))
        view.observe(t,(100,300-400*h,8))
        if i == 26:
            predicted = view.predict(t+.08)
            free = view.arc.at(t+.08)
            assert predicted[1] < free[1]
    assert view.response is not None
    track = Track()
    track.view = view
    track.sample(1., (100,300,8))
    assert not track.sample(1.05, (100,300,18))["arc"]


def test_track_export(tmp_path):
    cameras = [Camera(i) for i in range(2)]
    with pytest.raises(ValueError):
        save_tracks(cameras,tmp_path)
    now = time.perf_counter()
    for camera in cameras:
        for delay in [11.,.3,.1]:
            camera.track_log.append(dict(stamp=now-delay, ball=None))
    saved = save_tracks(cameras,tmp_path)
    assert saved["samples"] == 4
    with open(saved["file"]) as f:
        trace = json.load(f)
    assert list(trace) == ["table","arm"]
    assert set(trace["arm"][0]) == {"stamp","ball"}
    cameras[0].stop()
    assert not cameras[0].track_log


def test_reacquire_after_loss():
    detector = Appearance()
    for center,color in [((36,40),(255,0,0)),((219,40),(255,255,255))]:
        frame = np.zeros((100,260,3),np.uint8)
        cv2.circle(frame,center,12,color,-1)
        assert detector.locate(frame)[:2] == pytest.approx(center,abs=1)
        for _ in range(4):
            assert detector.locate(frame*0) is None
        assert detector.last is None


def test_rest_after_bounce_does_not_generate_more_impacts():
    track = Track()
    for i in range(70):
        t = i/20
        d = t%.4
        h = 4.905*d*(.4-d) if t < .8 else 0.
        row = track.sample(t,(300,260-600*h,12.),[300,276])
    assert row["reversals"] == 1
    assert row["state"] is None and row["ahead"] is None
    assert row["line"] is not None
    moved = track.sample(3.5,(300,260,12.),[328,277])
    assert moved["line"] is None and not moved["arc"]


def test_vertical_shadow_requires_paired_reversals_near_blade():
    cams = [Camera(i) for i in range(2)]
    marks = []
    for i,cam in enumerate(cams):
        track = Track()
        scale = (600.,900.)[i]
        for j in range(15):
            t = j/20+i*.01
            d = t%.4
            h = 4.905*d*(.4-d)
            ball = (300,260-scale*h,scale*.02)
            row = track.sample(t,ball,[300,275])
            cam.track_log.append(dict(stamp=t,mode="auto",fast=False,**row))
        marks.append([300,260-.1*scale,scale*.02])
    pixels = np.asarray(marks)
    key = ("auto",False)
    assert learned_height(cams,.71,key,pixels) == pytest.approx(.1)
    assert learned_height(cams,.92,key,pixels) is None
    assert learned_height(cams,.71,("white",False),pixels) is None
    cams[0].track_log[-1]["line"]["hit"] -= .2
    assert learned_height(cams,.71,key,pixels) is None


@pytest.mark.parametrize("hue",[1,72,178])
def test_color_memory_wraps_red_and_does_not_fill_absent_frames(hue):
    detector = Appearance()
    pixel = np.uint8([[[hue,235,240]]])
    color = cv2.cvtColor(pixel,cv2.COLOR_HSV2BGR)[0,0].tolist()
    frame = np.zeros((135,180,3),np.uint8)
    for x in (60,65,70):
        frame[:] = 0
        cv2.circle(frame,(x,60),19,color,-1)
        assert detector.locate(frame)[:2] == pytest.approx([x,60],abs=1)
    frame[:] = 0
    cv2.rectangle(frame,(15,68),(154,87),color,-1)
    assert detector.locate(frame) is None
