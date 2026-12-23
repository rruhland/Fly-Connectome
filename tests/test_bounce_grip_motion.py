"""Held ball, genuine drop, and replay without any images or motor transport."""
import json

import numpy as np
import pytest

from scripts.bouncing.desk import DeskFrames
from scripts.bouncing.grip_motion_audit import pair
from scripts.continual.bounce_grip import Grip, motion
from scripts.continual.bounce_scene import IDENTITY


def sequence(*,move=True,grip=True,record=None,enabled=True,review=False,follow=None):
    frames = DeskFrames([390,380,76],0.)
    frames.use_pause()
    if record is None:
        frames.use_edge(grip=grip,enabled=enabled)
    else:
        frames.restore_context(record)
    d = frames.track
    if review:
        d.review = True
    patch = np.random.default_rng(133).integers(32,46,(32,20),dtype=np.uint8)
    samples = []
    for i in range(1,11+int(follow is not None)):
        t = i*.05
        dy = 0 if i<10 else 15 if i==10 else follow
        ball = [390,160+dy,20]
        row = dict(stamp=t,mode="auto",fast=False,blade=[390,380],transform=IDENTITY,ball=ball)
        if record is None:
            image = np.full((480,640),39,np.uint8)
            offset = min(dy,15) if move else 0
            image[120+offset:152+offset,412:432] = patch
            row["gray"] = image
        data = dict(table=[row],arm=[dict(row,ball=[320,120+dy,23])])
        for stamp,_,face,_,marks in frames.take(data,t):
            frames.point(stamp,face,marks,np.zeros(3))
        samples.append(d.released)
    d.verify()
    result = {}
    frames.save_context(result)
    return d,samples,json.loads(json.dumps(result,allow_nan=False))


@pytest.mark.parametrize("enabled",[False,True])
def test_dim_finger_moves_with_ball(enabled):
    old,_,_ = sequence(grip=False,enabled=enabled)
    assert old.released
    d,samples,record = sequence(enabled=enabled)
    assert not any(samples) and d.vetoes
    assert d.rest is None and d.rejected==.5
    assert motion(record["grip1"][0])
    replay,states,_ = sequence(record=record)
    assert isinstance(replay,Grip) and replay.vetoes==d.vetoes and states==samples


def test_separate_motion_and_old_recordings():
    d,states,record = sequence(move=False)
    assert d.released and not d.vetoes
    assert sequence(record=record)[1]==states
    old,states,record = sequence(grip=False)
    assert "grip1" not in record
    replay,again,_ = sequence(record=record)
    assert not isinstance(replay,Grip) and old.released and again==states


def test_check_following_frame_only_once():
    d,states,_ = sequence(review=True,follow=62)
    assert not states[-2] and d.released and d.cue=="continued"
    d,states,_ = sequence(review=True,follow=24)
    assert not any(states) and d.rest is None


def test_replay_rejects_damaged_support_observations():
    _,_,record = sequence()
    row = record["grip1"][0]
    row["down"] += .5
    with pytest.raises(ValueError,match="Grip evidence"):
        sequence(record=record)
    row["texture"] = float("nan")
    with pytest.raises(ValueError,match="Invalid grip"):
        sequence(record=record)
    with pytest.raises(ValueError,match="Invalid grip"):
        sequence(record={"grip1":[]})


def test_unpaired_scene_is_not_a_comparison():
    with pytest.raises(ValueError,match="Different scenes"):
        pair({1:None},{2:None})
