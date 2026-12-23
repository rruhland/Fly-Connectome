"""No camera, network or arm access."""
import json
import time
from collections import deque
from threading import Event

import cv2
import numpy as np
import pytest

from scripts.bouncing import cameras, ready_views
from scripts.bouncing.desk import DeskFrames
from scripts.bouncing.latency_score import Delivered, archived
from scripts.bouncing.plate_score import BODIES, CL694, HOME, build, run
from scripts.bouncing.practice import replay, save
from scripts.bouncing.sandbox_demo import SANDBOX


def held():
    image = np.full((480,640,3),110,np.uint8)
    cv2.ellipse(image,(342,380),(75,26),10,0,360,(26,29,181),-1)
    cv2.circle(image,(345,192),19,(10,127,246),-1)
    return image


def test_direct_camera_rotation_gain_and_exposure_change(monkeypatch):
    raw = held()//8
    class Fake:
        released = False
        def isOpened(self):
            return True
        def get(self,*args):
            return -4
        def set(self,*args):
            return True
        def read(self):
            time.sleep(.005)
            return True,raw.copy()
        def release(self):
            self.released = True
    stream = Fake()
    monkeypatch.setattr(cv2,"VideoCapture",lambda *_:stream)
    monkeypatch.setattr(cameras,"Track",lambda:pytest.fail("unexpected monitor tracker"))
    monkeypatch.setattr(cv2,"imencode",lambda *_:pytest.fail("unexpected camera encoding"))
    cam = cameras.Camera(0,180,native=True)
    try:
        fast = cam.frame("auto",0,True)
        expected = raw[::-1,::-1]
        np.testing.assert_array_equal(fast["image"],cameras.LIFT[expected])
        auto = cam.frame("auto",fast["stamp"],False)
        assert auto["stamp"]>fast["stamp"] and not auto["fast"]
        np.testing.assert_array_equal(auto["image"],expected)
        assert not cam.track_log and not cam.samples
    finally:
        thread = cam.thread
        cam.stop()
        if thread:
            thread.join(1)
    assert stream.released and cam.latest is None


@pytest.mark.parametrize("native",[True,False])
def test_desk_poll_uses_capture_time_and_never_paints_source(monkeypatch,native):
    image = held()
    stamp = time.perf_counter()
    if native:
        frame = dict(image=image,stamp=stamp,mode="auto",fps=30.,fast=True)
    else:
        frame = cameras.monitor(image,True,stamp,30,"auto",cameras.Track(),None)
        assert "jpeg" in json.loads(json.dumps(frame)) and "image" not in frame
    feed = ready_views.Views.__new__(ready_views.Views)
    feed.closed = Event()
    feed.rows = [deque(),deque()]
    feed.previews = [None,None]
    feed.drop_ring = (0,(342,110,20),False)
    feed.remote = not native
    feed.orange = feed.fast = feed.desk = True
    class Source:
        def frame(self,*args):
            feed.closed.set()
            return frame
    feed.cameras = [Source(),Source()]
    monkeypatch.setattr(ready_views,"remote",feed.cameras[0].frame)
    feed.poll(0)
    row, = feed.rows[0]
    assert row["native"]==native and row["processed"]>=stamp==row["stamp"]
    assert row["ball"] is not None and row["blade"] is not None
    assert "ms" in feed.previews[0][2]
    preview = cv2.imdecode(np.frombuffer(feed.previews[0][1],np.uint8),1)
    assert preview[55,181,0]>180
    np.testing.assert_array_equal(image,held())
    frames = DeskFrames(np.array([342,380,75]),stamp-.1)
    assert len(list(frames.take(feed.read(),stamp)))==1
    assert not list(frames.take(feed.read(),stamp+.5))
    assert frames.processing==[[stamp,row["processed"],native]]


def test_held_replay_has_no_images_in_summary():
    data = archived([np.stack([held()[:,:,::-1]]*2)],repeats=1)
    assert data["summary"]["ball"]["shared"]==2
    assert data["summary"]["blade"]["shared"]==1
    assert len(json.dumps(data,allow_nan=False))<1000


def test_simulation_delivers_each_view_only_after_its_budget():
    cam = Delivered(BODIES["bright"],np.random.default_rng(3),budget=(28,17))
    for rows in cam.rows.values():
        rows.append({"stamp":1.})
    assert not cam.feed(1.016)["arm"]
    assert cam.feed(1.020)==dict(arm=[{"stamp":1.}],table=[])
    assert cam.feed(1.029)["table"]==[{"stamp":1.}]


@pytest.mark.skipif(not (SANDBOX/"tests/bridge_fake.py").is_file(),reason="Requires Sandbox fixture")
def test_processing_diagnostics_survive_save_without_changing_motor_replay(tmp_path):
    class Timed(Delivered):
        def __init__(self,body,rng):
            super().__init__(body,rng,budget=(9,1))

        def feed(self,t):
            data = super().feed(t)
            for row in data["table"]:
                row.update(native=True,processed=row["stamp"]+.009)
            return data

    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    result,trial = run(model,arm,97216,BODIES["bright"],"pan",camera_factory=Timed)
    assert result["trigger"]
    path = save(trial,"Demo",demo=True,root=tmp_path)
    data = json.loads(path.read_bytes())
    assert data["summary"]["table_processing_ms_p50_p95"]==[9.,9.]
    assert all(native and t<end for t,end,native in data["table_processing"])
    assert replay(model,path)["verified"]==len(trial.session.log)
