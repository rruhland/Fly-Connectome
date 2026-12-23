import json
import time
from zipfile import ZipFile

import cv2
import numpy as np

from scripts.bouncing.console import Operator
from scripts.bouncing.drop_clips import DropClips


def test_no_default_recording():
    assert Operator(reactive=True).clips is None


def test_two_clips_have_separate_stamps_and_no_frames_outside_window(tmp_path):
    clips = DropClips(2)
    image = np.full((48,64,3),137,np.uint8)
    start = time.perf_counter()
    clips.start()
    for n in range(3):
        t = start+4*n
        for j in range(2):
            for i in range(-100 if not n else -40,2):
                clips.frame(j,t+i*.05+j*.004,image)
        clips.triggered(t)
        clips.save(tmp_path/"drops"/f"{n}.json",t)
        for j in range(2):
            clips.frame(j,t+.5,image)
            clips.frame(j,t+1.5,image)
    clips.stop()
    clips.pool.shutdown(wait=True)
    assert not (tmp_path/"clips"/"2.zip").exists()
    for n in range(2):
        with ZipFile(tmp_path/"clips"/f"{n}.zip") as z:
            meta = json.loads(z.read("frames.json"))
            t = meta["active"]
            assert t==start+4*n
            for view in ("table","wrist"):
                rows = meta[view]
                assert rows[-1]["stamp"]==t+.5
                assert all(t-.6<=r["stamp"]<=t+1 for r in rows)
                assert cv2.imdecode(np.frombuffer(z.read(rows[0]["key"]),np.uint8),1).shape==image.shape
            assert meta["table"][0]["stamp"]!=meta["wrist"][0]["stamp"]


def test_early_trigger_keeps_late_drop_and_bounds_waiting_buffer(tmp_path):
    clips = DropClips(1)
    clips.start()
    t = time.perf_counter()-3.
    image = np.zeros((24,32,3),np.uint8)
    for j in range(2):
        for i in range(-600,1):
            clips.frame(j,t+i/30,image)
        assert len(clips.streams[j])<25
    clips.triggered(t)
    for j in range(2):
        for i in range(1,91):
            clips.frame(j,t+i/30,image)
    clips.save(tmp_path/"drops"/"late.json",t)
    clips.stop()
    clips.pool.shutdown(wait=True)
    assert not clips.tails
    with ZipFile(tmp_path/"clips"/"late.zip") as z:
        meta = json.loads(z.read("frames.json"))
        for name in ("wrist","table"):
            stamps = [r["stamp"] for r in meta[name]]
            assert stamps[0]<=t-.5 and stamps[-1]==t+3.
            assert t+2.4 in stamps
