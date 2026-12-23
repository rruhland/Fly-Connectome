"""Lookup equivalence and offline camera timing controls. No device access."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.bouncing.blade_speed import legacy, reference_mask
from scripts.bouncing.camera_timing import replay, schedule, timestamps
from scripts.bouncing.plate_score import BODIES, Camera
from scripts.bouncing.witness_score import wrist
from scripts.continual.bounce_desk import red_face, red_mask
from scripts.continual.bounce_phase import interval
from scripts.continual.bounce_witness import Witness


def test_red_mask_agrees_for_every_8_bit_color():
    # Include exact threshold ties and products outside the sensor range.
    values = np.arange(256,dtype=np.uint8)
    pixels = np.empty((256,256,3),np.uint8)
    pixels[:,:,1] = values
    pixels[:,:,2] = values[:,None]
    for blue in range(256):
        pixels[:,:,0] = blue
        np.testing.assert_array_equal(red_mask(pixels),reference_mask(pixels))


def test_blade_center_and_axes_identical_on_strided_image():
    frame = np.zeros((480,640,3),np.uint8)
    cv2.ellipse(frame,(403,386),(78,23),12,0,360,(27,28,171),-1)
    mirrored = frame[:,::-1]
    for a,b in zip(red_face(mirrored),legacy(mirrored),strict=True):
        assert a is not None
        np.testing.assert_array_equal(a,b)


def test_replay_uses_one_window_and_preserves_relative_phase(tmp_path):
    file = tmp_path/"timeline.jsonl"
    file.write_text('["table",2]\n["arm",2.009]\n["table",2.05]\n["arm",2.059]\n')
    a,b = timestamps(file)
    np.testing.assert_allclose(b-a,.009)
    with pytest.raises(ValueError,match="short"):
        schedule((a,b),np.random.default_rng(42))
    file.write_text('["table",2]\n["arm",2]\n["table",2]\n["arm",3]\n')
    with pytest.raises(ValueError,match="increasing"):
        timestamps(file)
    t = np.arange(0.,25.,.050)
    a,b = schedule((t,t+.009),np.random.default_rng(5))
    assert a.min()>=0 and b.max()<10.
    np.testing.assert_allclose((b[0]-a[0]+.05)%.05,.009)


def test_only_completed_marks_visible_with_replayed_processing():
    t = np.arange(0.,30.,.05)
    camera = Camera(BODIES["room"],np.random.default_rng(36))
    replay(camera,(t,t+.009),faster_table=True)
    when = camera.times[0]
    world = SimpleNamespace(ball=np.array([0.,0.,.2]),blade=np.zeros(3),v=np.zeros(3))
    camera.capture(when,world)
    row = camera.rows["table"][0]
    assert row["stamp"]==pytest.approx(when+camera.body.delay)
    assert row["processed"]==pytest.approx(row["stamp"]+.001)
    sample = camera.feed(when)
    assert not sample(row["processed"]-.00001)["table"]
    assert sample(row["processed"])["table"]==[row]


def test_idle_cadence_rejects_future_or_stale_history():
    history = [[i*.048,i*.048+.009,True] for i in range(8)]
    now = history[-1][1]
    assert interval(now,history)==pytest.approx(.027)
    assert interval(now-.001,history)==1/30
    assert interval(now+.1,history)==1/30
    assert interval(now,history[:3])==1/30


def test_trace_ends_without_repeating_last_observation():
    camera = Camera(BODIES["room"],np.random.default_rng(36))
    axes = np.array([0.,5.,10.01])
    replay(camera,(axes,axes),delivery_saving=.02)
    world = SimpleNamespace(ball=np.array([0.,0.,.2]),blade=np.zeros(3),v=np.zeros(3))
    when = camera.times[0]
    camera.capture(when,world)
    camera.capture(11.,world)
    assert np.isinf(camera.times).all()
    for rows in camera.rows.values():
        assert len(rows)==1
        assert rows[0]["stamp"]==pytest.approx(when+camera.body.delay-.02)


def test_wrist_processing_and_mode_are_checked_at_readout():
    row = dict(mode="auto",fast=True,stamp=1.,processed=1.006)
    data = dict(arm=[row])
    assert wrist(data,1.005,("auto",True)) is None
    assert wrist(data,1.006,("auto",True))==row
    assert wrist(data,1.08,("auto",True)) is None
    data["arm"].append(dict(row,fast=False))
    assert wrist(data,1.01,("auto",True)) is None


def test_wrist_cannot_trigger_alone_or_after_table_evidence_expires():
    def held():
        state = Witness([360,380,78])
        for i in range(9):
            state.observe(i*.033,[360,150,20],[310,110,25],[360,380])
        assert state.rest is not None
        return state
    state = held()
    assert state.confirm(.27,[310,133,25]) is None
    state.observe(.297,[360,158,20],[310,110,25],[360,380])
    assert not state.released
    assert state.confirm(.39,[310,133,25]) is None
    when,h = state.confirm(.322,[310,133,25])
    assert state.cue=="witness" and state.released
    assert when==.297 and h==pytest.approx(.196)
    assert state.confirm(.335,[310,133,25]) is None
