import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.bouncing.desk import DeskFrames
from scripts.bouncing.dip_audit import waiting
from scripts.bouncing.waiting import save_wait
from scripts.continual.bounce_carry import Carry, context, coupled, replay_events
from scripts.continual.bounce_scene import IDENTITY


def sample(carry=True, *, pixels=True, delta=0., register=True, replay=None):
    view = DeskFrames([390,380,76],0.)
    view.use_pause()
    view.use_carry(replay=replay)
    image = np.random.default_rng(342).integers(0,150,(480,640),dtype=np.uint8)
    samples,marks = [],[]
    for i in range(1,10):
        t = i/30
        step = 18 if i==9 else 0
        turn = delta if i==9 else 0.
        row = dict(stamp=t,mode="auto",fast=True,blade=[390,380],ball=[390,154+step,20])
        if register:
            row["transform"] = IDENTITY+np.array([[0.,0.,0.],[0.,0.,-turn]])
        if pixels and replay is None:
            row["gray"] = cv2.convertScaleAbs(np.roll(image,int(turn+step*carry),axis=0),
                                               alpha=1.45 if i==9 else 1.,beta=3)
        data = dict(table=[row],arm=[dict(row,ball=[307,111+step,22])])
        for stamp,_,blade,_,pair in view.take(data,t):
            point = view.point(stamp,blade,pair,np.zeros(3))
            samples.append(dict(stamp=stamp,sampled=t))
            marks.append([blade,*pair])
            if i==8:
                assert view.locked(t)
    return view,point,samples,marks


@pytest.mark.parametrize("turn",[0.,11.,-19.])
def test_motion_is_relative_to_registered_scene(turn):
    for carry in (True,False):
        view,point,_,_ = sample(carry,delta=turn)
        assert view.carry.released != carry
        assert (point is None) == carry
        assert view.carry.frame is None
        event, = view.carry.events
        assert coupled(event) == carry
        if carry:
            assert not view.carry.rest and not view.carry.history and not view.carry.samples
        replay,_,_,_ = sample(replay=json.loads(json.dumps(view.carry.events)))
        replay.carry.verify()
        assert replay.carry.released == view.carry.released


def test_missing_context_never_invents_positive_evidence():
    for view,_,_,_ in (sample(pixels=False),sample(register=False)):
        assert view.carry.released and not view.carry.events
    frame = np.zeros((240,320),np.uint8)
    assert context(frame,IDENTITY,160.,39.,20.) is None
    assert context(frame,np.zeros((3,3)),160.,139.,20.) is None
    assert context(frame,np.eye(3),160.,139.,20.).shape == (22,45)
    assert not coupled(dict(contrast=1.,fixed=.1,moving=.98))
    assert not coupled(dict(contrast=50.,fixed=.95,moving=.98))


def test_untriggered_hold_replays_without_raw_frames(tmp_path):
    frames,_,samples,marks = sample()
    trial = SimpleNamespace(active=None,frames=frames,samples=samples,marks=marks,
                            session=SimpleNamespace(log=[dict(wrote=False)]*9))
    save_wait(trial,[[.24,True],[.30,False]],"Hold",tmp_path)
    path = tmp_path/"waiting/latest.json"
    result = waiting(path)
    assert result["triggers"]["prior"] and result["triggers"]["ready"] is None
    data = json.loads(path.read_bytes())
    assert len(data["context"])==1 and "gray" not in path.read_text()
    data["context"][0]["down"] += .2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="held position"):
        waiting(path)


def test_unrelated_or_invalid_context_cannot_be_replayed():
    row = sample()[0].carry.events[0]
    for invalid in ([row,row], [dict(row,moving=1.1)], [dict(row,fixed=float("nan"))],
                    [dict(row,source=row["stamp"]+.01)], [dict(row,released=True)], [True], {}):
        with pytest.raises(ValueError,match="context"):
            replay_events(invalid)
    detector = Carry([390,380,76],replay=[row])
    with pytest.raises(ValueError,match="Unmatched"):
        detector.verify()
