import json
import time

import cv2
import numpy as np
import pytest

from scripts.continual.bounce_view import Rebound
from scripts.bouncing.appearance import Appearance
from scripts.bouncing.cameras import Camera, Track, save_tracks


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
