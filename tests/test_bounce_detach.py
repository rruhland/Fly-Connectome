import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.desk import DeskFrames
from scripts.bouncing.dip_audit import waiting
from scripts.bouncing.waiting import save_wait
from scripts.continual.bounce_detach import Detach, separate
from scripts.continual.bounce_scene import IDENTITY


def sequence(case="release", *, replay=None):
    frames = DeskFrames([390,380,76],0.)
    frames.use_pause()
    if replay is None:
        frames.use_detach()
    else:
        frames.restore_context(replay)
    image = np.random.default_rng(445).integers(0,180,(480,640),dtype=np.uint8)
    samples, marks = [], []
    for i in range(1,11):
        t = i/30
        down = 0 if i<9 else 18 if i==9 else 45
        offset = min(down,18)
        wt = t
        ball = [390,154+down,20]
        wrist = [307,111+down,22]
        blade = [390,380]
        if i==10:
            if case=="late":
                t = wt = .40
            if case=="moving":
                offset = down
            if case=="reused":
                wt = .30
            if case=="stopped":
                ball[1] = 176
            if case=="side":
                blade[0] += 44
            if case=="lost":
                ball = None
            if case=="wrist":
                wrist = None
        row = dict(stamp=t,mode="auto",fast=True,blade=blade,ball=ball,transform=IDENTITY)
        if replay is None and not (i==10 and case=="blank"):
            row["gray"] = np.roll(image,offset,axis=0)
        data = dict(table=[row],arm=[dict(row,stamp=wt,ball=wrist)])
        for stamp,_,face,_,pair in frames.take(data,t):
            point = frames.point(stamp,face,pair,np.zeros(3))
            samples.append(dict(stamp=stamp,sampled=t))
            marks.append([face,*pair])
            if i==9:
                assert frames.locked(t) and frames.track.pending is not None
                assert point is None and not frames.track.released
    frames.track.verify()
    assert frames.track.pending is frames.track.frame is None
    trial = SimpleNamespace(active=None,frames=frames,samples=samples,marks=marks,
                            session=SimpleNamespace(log=[dict(wrote=False)]*len(samples)))
    return trial,point


def test_recheck_needs_a_fresh_independent_descent():
    trial,point = sequence()
    track = trial.frames.track
    assert track.released and track.cue=="separated"
    assert point[2]==pytest.approx(.155)
    event, = track.events
    check, = track.checks
    assert Detach.challenge(event) and separate(check)
    assert check["source"]==event["stamp"]
    saved = {}
    trial.frames.save_context(saved)
    restored,p = sequence(replay=json.loads(json.dumps(saved)))
    assert restored.frames.track.released
    np.testing.assert_allclose(p,point)
    check["down"] += .03
    with pytest.raises(ValueError,match="preceding mark"):
        sequence(replay=saved)


@pytest.mark.parametrize("case",["late","moving","reused","stopped","side","lost","wrist","blank"])
def test_one_chance_then_reacquire(case,tmp_path):
    trial,point = sequence(case)
    track = trial.frames.track
    assert not track.released and point is None
    assert track.rest is track.radius is track.anchor is None
    assert track.rejected==trial.samples[-1]["stamp"]
    assert bool(track.checks)==(case=="moving")
    save_wait(trial,[[.24,True],[track.rejected,False]],"Hold",tmp_path)
    path = tmp_path/"waiting/latest.json"
    assert "gray" not in path.read_text()
    assert waiting(path)["triggers"]["ready"] is None
    with pytest.raises(ValueError,match="separation history"):
        sequence(case,replay=dict(separation=[]))


def test_unobserved_comparison_is_not_replayed():
    saved = {}
    sequence()[0].frames.save_context(saved)
    with pytest.raises(ValueError,match="Unmatched separation"):
        sequence("reused",replay=saved)
